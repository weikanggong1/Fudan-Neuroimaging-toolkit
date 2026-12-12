"""MCFLIRT CUDA kernels. Compiled on demand with the NVRTC shipped with CUDA."""

SOURCE = r"""
// All distances and transforms use FSL scaled mm. Keep double precision for
// matrix composition and float32 for NEWIMAGE sampling and the line search.
struct Grid { int x, y, z; };
struct Geometry {
    Grid mov, ref;
    double spacing[3], scale;
    float upper[3], smooth[3];
};
struct Matrix {
    double m[3][4];

    // Equivalent to _axis_rotation (float theta, sin, cos; double basis).
    // For pure Euler axes, only the rotation axis has a non-unit norm.
    __device__ void compose(const double *p, const double *centre) {
        double s[3], c[3], a[3];
        #pragma unroll
        for (int i=0; i<3; ++i) {
            float theta = float(fabs(p[i]));
            double u = theta < 1.e-8 ? 1. : p[i]/theta;
            a[i] = u*u;
            s[i] = theta < 1.e-8 ? 0. : (p[i]<0. ? -sinf(theta) : sinf(theta));
            c[i] = theta < 1.e-8 ? 1. : double(cosf(theta));
        }
        // Rx @ Ry @ Rz, with the signed Euler convention from FLIRT.
        m[0][0] = a[0]*c[1]*c[2];
        m[0][1] = a[0]*c[1]*s[2];
        m[0][2] = -a[0]*s[1]*a[2];
        m[1][0] = s[0]*s[1]*c[2]-c[0]*a[1]*s[2];
        m[1][1] = s[0]*s[1]*s[2]+c[0]*a[1]*c[2];
        m[1][2] = s[0]*c[1]*a[2];
        m[2][0] = c[0]*s[1]*c[2]+s[0]*a[1]*s[2];
        m[2][1] = c[0]*s[1]*s[2]-s[0]*a[1]*c[2];
        m[2][2] = c[0]*c[1]*a[2];
        #pragma unroll
        for (int i=0; i<3; ++i)
            m[i][3] = centre[i]-(m[i][0]*centre[0]+m[i][1]*centre[1]+m[i][2]*centre[2])+p[i+3];
    }

    // Inverse of the full 3x3: rounding in the FSL basis means R.T is
    // not exactly its inverse. Coefficients are narrowed only at the end.
    __device__ void pull(float coeff[3][4], const Geometry &g) const {
        double r[3][3];
        #pragma unroll
        for (int i=0; i<3; ++i) {
            #pragma unroll
            for (int j=0; j<3; ++j) {
                int x=(j+1)%3, y=(j+2)%3, u=(i+1)%3, v=(i+2)%3;
                r[i][j]=m[x][u]*m[y][v]-m[x][v]*m[y][u];
            }
        }
        double det=m[0][0]*r[0][0]+m[0][1]*r[1][0]+m[0][2]*r[2][0];
        #pragma unroll
        for (int i=0; i<3; ++i) {
            double f=1./(det*g.spacing[i]);
            #pragma unroll
            for (int j=0; j<3; ++j) coeff[i][j]=float(f*r[i][j]*g.scale);
            coeff[i][3]=float(-f*(r[i][0]*m[0][3]+r[i][1]*m[1][3]+r[i][2]*m[2][3]));
        }
    }

    // Only the rotation and translation from fsl_parameters_from_affine are
    // fitted. Recover the first two orthonormal columns before rotmat2euler.
    __device__ void decompose(double *p, const double *centre) const {
        double xx=0., xy=0., yy=0., xz=0., yz=0., zz=0.;
        for (int i=0; i<3; ++i) {
            double x=m[i][0], y=m[i][1], z=m[i][2];
            xx+=x*x; xy+=x*y; yy+=y*y; xz+=x*z; yz+=y*z; zz+=z*z;
            p[i+3]=x*centre[0]+y*centre[1]+z*centre[2]+m[i][3]-centre[i];
        }
        float sx=float(sqrt(xx)), sy=float(sqrt(fmax(0., yy-xy*xy/(sx*sx))));
        float a=float(xy/(sx*sy));
        double u=xz/sx, v=yz/sy-a*u;
        float sz=float(sqrt(fmax(0., zz-u*u-v*v))), b=float(u/sz), c=float(v/sz);
        double r[3][3];
        for (int i=0; i<3; ++i) {
            r[i][0]=m[i][0]/sx;
            r[i][1]=m[i][1]/sy-a*r[i][0];
            r[i][2]=m[i][2]/sz-b*r[i][0]-c*r[i][1];
        }
        float cy=float(sqrt(r[0][0]*r[0][0]+r[0][1]*r[0][1]));
        p[0]=(cy<1.e-4) ? float(atan2(double(float(-r[2][1])),double(float(r[1][1]))))
                          : float(atan2(double(float(r[1][2]/cy)),double(float(r[2][2]/cy))));
        p[1]=float(atan2(double(float(-r[0][2])),cy<1.e-4 ? 0. : double(cy)));
        p[2]=(cy<1.e-4) ? 0. : float(atan2(double(float(r[0][1]/cy)),double(float(r[0][0]/cy))));
    }
};

__device__ float interpolate(const float *data, Grid shape, float x, float y, float z) {
    int i=min(int(x),shape.x-2), j=min(int(y),shape.y-2), k=min(int(z),shape.z-2);
    int a=shape.y*shape.z, b=shape.z;
    x-=i; y-=j; z-=k;
    const float *d=data+i*a+j*b+k;
    float t1=(d[a]-d[0])*x+d[0], t2=(d[a+1]-d[1])*x+d[1];
    float t3=(d[a+b]-d[b])*x+d[b], t4=(d[a+b+1]-d[b+1])*x+d[b+1];
    float t5=(t3-t1)*y+t1, t6=(t4-t2)*y+t2;
    return (t6-t5)*z+t5;
}

struct Shared {
    float coeff[3][4], moments[6], cost;
    double point[6], centre[3];
    float4 counts[2048];
};

// Adding k ones at a time is exact inside a float32 binade. At an
// exponent change, preserve rounding at each addition, including ties.
__device__ float add_units(float total, int k) {
    float end=total+k;
    if (end<16777216.f && ((__float_as_uint(total)^__float_as_uint(end))>>23)==0)
        return end;
    for (int i=0; i<k; ++i) total+=1.f;
    return total;
}

struct Objective {
    Shared *s;
    const float *reference, *moving;
    float *rows;
    const Geometry *grid;
    int evaluations;

    __device__ __noinline__ float evaluate(int axis, float offset) {
        ++evaluations;
        const Geometry &g=*grid;
        int id=threadIdx.x, nx=g.ref.x, ny=g.ref.y, nz=g.ref.z, n=ny*nz;
        if (!id) {
            double p[6];
            for (int i=0; i<6; ++i) p[i]=s->point[i]+(i==axis ? offset : 0.f);
            Matrix transform;
            transform.compose(p,s->centre);
            transform.pull(s->coeff,g);
        }
        __syncthreads();
        // One thread per row preserves the sequential x-coordinate updates
        // and ordered float32 sums. Consecutive threads visit adjacent z.
        for (int row=id; row<n; row+=blockDim.x) {
            int y=row/nz, z=row%nz;
            float lo=0.f, hi=nx-1.f, pos[3], step[3];
            #pragma unroll
            for (int j=0; j<3; ++j) {
                const float *q=s->coeff[j];
                pos[j]=(y*q[1]+z*q[2])+q[3]; step[j]=q[0];
                if (fabsf(step[j]) < 1.e-8f) {
                    if (pos[j]<0.f || pos[j]>g.upper[j]) lo=nx;
                } else {
                    float a=-pos[j]/step[j], b=(g.upper[j]-pos[j])/step[j];
                    lo=fmaxf(lo,ceilf(fminf(a,b)));
                    hi=fminf(hi,floorf(fmaxf(a,b)));
                }
            }
            lo=fminf(lo,float(nx));
            for (int j=0; j<3; ++j) pos[j]+=lo*step[j];
            float t[6]={};
            int ordered=z*ny+y, units=0, extra=0;
            float first=0.f, last=0.f;
            float *weights=rows+6*n+ordered*(nx+4);
            for (int x=int(lo); x<=hi; ++x) {
                float w=1.f;
                #pragma unroll
                for (int j=0; j<3; ++j) {
                    float p=pos[j], d=g.upper[j]-p, h=g.smooth[j];
                    w*=p<h ? p/h : (d<h ? d/h : 1.f);
                    if (p<0.f || p>g.upper[j]) w=0.f;
                }
                if (w>0.f) {
                    float v=interpolate(moving,g.mov,pos[0],pos[1],pos[2]);
                    float r=reference[x*n+row];
                    // Normally a row has a tapered first voxel, a run of
                    // ones and a tapered last voxel. Store any further
                    // weights explicitly for rows along oblique boundaries.
                    if (last>0.f) weights[4+extra++]=w;
                    else if (w==1.f) ++units;
                    else if (!units && !first) first=w;
                    else last=w;
                    t[1]+=w*r; t[2]+=(w*r)*r;
                    t[3]+=w*v; t[4]+=(w*v)*v; t[5]+=(w*r)*v;
                }
                for (int j=0; j<3; ++j) pos[j]+=step[j];
            }
            if (ordered<2048) s->counts[ordered]=make_float4(first,units,last,extra);
            else {
                weights[0]=first; weights[1]=units;
                weights[2]=last; weights[3]=extra;
            }
            for (int j=1; j<6; ++j) rows[j*n+row]=t[j];
        }
        __syncthreads();
        // NEWIMAGE leaves both running counts live across row and plane
        // boundaries. Preserve the original order of float32 additions.
        if (!id) {
            float count=0.f, row_count=0.f, plane_count=0.f;
            for (int z=0; z<nz; ++z) {
                for (int y=0; y<ny; ++y) {
                    int index=z*ny+y;
                    const float *weights=rows+6*n+index*(nx+4);
                    float4 packet=index<2048 ? s->counts[index] :
                        make_float4(weights[0],weights[1],weights[2],weights[3]);
                    count=add_units(count+packet.x,int(packet.y))+packet.z;
                    for (int k=0; k<int(packet.w); ++k) count+=weights[4+k];
                    row_count+=count;
                }
                plane_count+=row_count;
            }
            s->moments[0]=plane_count;
        }
        for (int i=id+nz; i<6*nz; i+=blockDim.x) {
            int j=i/nz, z=i%nz;
            float sum=0.f;
            for (int y=0; y<ny; ++y) sum+=rows[j*n+y*nz+z];
            rows[j*n+z]=sum;
        }
        __syncthreads();
        if (id>0 && id<6) {
            float sum=0.f;
            for (int z=0; z<nz; ++z) sum+=rows[id*n+z];
            s->moments[id]=sum;
        }
        __syncthreads();
        if (!id) {
            float *m=s->moments, count=m[0], sq=count*count;
            double denom=count-1.;
            float vx=m[2]/denom-m[1]*m[1]/sq, vy=m[4]/denom-m[3]*m[3]/sq;
            float cov=m[5]/denom-m[1]*m[3]/sq;
            s->cost=(count>2 && vx>0 && vy>0) ? 1.f-fabsf(cov/sqrtf(vx)/sqrtf(vy)) : 1.f;
        }
        __syncthreads();
        return s->cost;
    }
};

struct Sample { float x, y; };
__device__ float quadratic(Sample l, Sample m, Sample r, float fallback) {
    float a=(m.x-r.x)*(m.y-l.y)-(m.x-l.x)*(m.y-r.y);
    float b=-(m.x*m.x-r.x*r.x)*(m.y-l.y)+(m.x*m.x-l.x*l.x)*(m.y-r.y);
    float det=(m.x-r.x)*(r.x-l.x)*(l.x-m.x);
    if ((fabsf(det)>1.e-15f && a/det<0) || fabsf(a)<=1.e-15f) return fallback;
    return -b/(2.f*a);
}

// All threads follow the same scalar Brent search. Each call to evaluate
// collectively computes one NCC and synchronizes only the current CTA.
__device__ bool search(Objective &f, int axis, float tol, float guess, float &value) {
    Sample m={0.f, value==0.f ? f.evaluate(axis,0.f) : value};
    Sample l={guess*tol, f.evaluate(axis,guess*tol)};
    if (l.y==0.f) l.y=f.evaluate(axis,l.x);
    if (m.y==0.f) m.y=f.evaluate(axis,m.x);
    if (l.y<m.y) { Sample tmp=l; l=m; m=tmp; }
    float sign=m.x<l.x ? -1.f : 1.f;
    float rx=m.x+1.6f*(m.x-l.x);
    Sample r={rx,f.evaluate(axis,rx)};
    for (int k=0; m.y>r.y; ++k) {
        if (k>=256) return false;
        float maximum=m.x+3.2f*(r.x-m.x), fallback=m.x+1.6f*(r.x-l.x);
        float x=quadratic(l,m,r,fallback);
        if ((x-l.x)*sign<0 || (x-maximum)*sign>0) x=fallback;
        Sample t={x,f.evaluate(axis,x)};
        if ((x-m.x)*(x-l.x)<0) {
            if (t.y<m.y) { r=m; m=t; break; }
            l=t;
        } else if (t.y>m.y) {
            r=t; break;
        } else if ((x-r.x)*sign<0) {
            l=m; m=t;
        } else {
            l=m; m=r; r=t;
        }
    }
    float distance=float(0.1*tol);
    for (int k=0; k<100 && fabsf((r.x-l.x)/tol)>1.f; ++k) {
        float near=fabsf(r.x-m.x)>fabsf(l.x-m.x) ? r.x : l.x;
        float fallback=0.3819660f*near+(1.f-0.3819660f)*m.x;
        float x=quadratic(l,m,r,fallback);
        if (x<fminf(l.x,r.x) || x>fmaxf(l.x,r.x)) x=fallback;
        sign=r.x<l.x ? -1.f : 1.f;
        if (fabsf(x-l.x)<distance) x=l.x+sign*distance;
        if (fabsf(x-r.x)<distance) x=r.x-sign*distance;
        if (fabsf(x-m.x)<distance) x=fallback;
        if (fabsf(m.x-l.x)<0.4*tol) x=m.x+sign*0.5f*tol;
        if (fabsf(m.x-r.x)<0.4*tol) x=m.x-sign*0.5f*tol;
        Sample t={x,f.evaluate(axis,x)};
        if ((x-m.x)*(r.x-m.x)>0) { Sample tmp=l; l=r; r=tmp; }
        if (t.y<m.y) { r=m; m=t; }
        else l=t;
    }
    value=m.y;
    if (!threadIdx.x) f.s->point[axis]+=m.x;
    __syncthreads();
    return true;
}

extern "C" __global__ __launch_bounds__(256)
void fit(const float *data, const float *ref, const double *centres,
         const Geometry *g, Matrix *matrices, float *scratch, int *counts,
         int frames, int anchor, int stage, int iterations, int first, int stop) {
    __shared__ Shared s;
    __shared__ double initial[6];
    __shared__ int done;
    int block=blockIdx.x, id=threadIdx.x;
    // Only stage 0 has propagation. The two chains on opposite sides of
    // the reference are independent. The final external frame starts at I.
    int step=block==0 ? 1 : -1;
    // Only data is chunk-local. t, anchor, seed, centres, matrices and
    // counts use global time indices, including the first row of a chunk.
    int start=first+block;
    if (!stage) start=step>0 ? max(first,anchor+1) : min(stop-1,anchor-1);
    for (int t=start; t>=first && t<stop; t+=step) {
        if (t==anchor) return;
        int seed=(stage==0 && t!=anchor+step && t<frames-1) ? t-step : t;
        if (!id) {
            for (int i=0; i<3; ++i) s.centre[i]=centres[3*t+i];
            matrices[seed].decompose(s.point,s.centre);
        }
        __syncthreads();
        long long stride=g->mov.x*g->mov.y*g->mov.z;
        long long workspace=(g->ref.x+10)*g->ref.y*g->ref.z;
        Objective f={&s,ref,data+(t-first)*stride,scratch+block*workspace,g,0};
        float value=0.f;
        double multiplier=stage==2 ? 0.1f : 0.8f;
        for (int major=0; major<iterations; ++major) {
            if (id<6) initial[id]=s.point[id];
            __syncthreads();
            for (int axis=0; axis<6; ++axis) {
                double base=(axis<3 ? .005f : .2f)*multiplier;
                float tol=1.f/float(1./base);
                if (!search(f,axis,tol,major ? 1.f : 10.f,value)) {
                    if (!id) counts[t]=-1;
                    return;
                }
            }
            if (!id) {
                double delta=0.;
                for (int i=0; i<6; ++i)
                    delta+=fabs(initial[i]-s.point[i])/((i<3 ? .005f : .2f)*multiplier);
                done=float(delta/12.)<1.f;
            }
            __syncthreads();
            if (done) break;
        }
        if (!id) {
            matrices[t].compose(s.point,s.centre);
            counts[t]+=f.evaluations;
        }
        if (stage) return;
        __syncthreads();
    }
}

extern "C" __global__
void resample(const float *data, const float *pull, const float *background,
              float *output, int nx, int ny, int nz) {
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if (row>=nx*nz) return;
    int t=blockIdx.y, x=row/nz, z=row%nz;
    long long volume=(long long)nx*ny*nz;
    const float *d=data+t*volume;
    const float *q=pull+t*12;
    float u=x*q[0]+z*q[2]+q[3], v=x*q[4]+z*q[6]+q[7], w=x*q[8]+z*q[10]+q[11];
    for (int y=0; y<ny; ++y) {
        bool inside=u>=-1 && u<nx && v>=-1 && v<ny && w>=-1 && w<nz;
        float value=background[t];
        if (inside) value=interpolate(d,{nx,ny,nz},fminf(nx-1,fmaxf(0.f,u)),
                                     fminf(ny-1,fmaxf(0.f,v)),fminf(nz-1,fmaxf(0.f,w)));
        output[t*volume+(x*ny+y)*nz+z]=value;
        u+=q[1]; v+=q[5]; w+=q[9];
    }
}
"""
