"""Plot an actual native-grid T1w patch around the largest left white-surface change."""
from pathlib import Path
import numpy as np
import nibabel as nib
from nibabel.freesurfer.io import read_geometry
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from evaluate_recon_gpu import plane_segments
import sys
def draw(ref, base, revised, output):
    img=nib.load(ref/'mri/orig.mgz')
    data=np.asarray(img.dataobj)
    matrix=np.linalg.inv(img.header.get_vox2ras_tkr())
    def surfaces(folder):
        def read(tissue):
            vertices,faces=read_geometry(str(folder/'surf'/('lh.'+tissue)))
            return nib.affines.apply_affine(matrix,vertices),faces
        return [read(t) for t in ('white','pial')]
    pairs=[surfaces(p) for p in (ref,base,revised)]
    assert np.array_equal(pairs[1][0][1],pairs[2][0][1])
    shift=np.linalg.norm(pairs[1][0][0]-pairs[2][0][0],axis=1)
    anchor=np.rint((pairs[1][0][0][shift.argmax()]+pairs[2][0][0][shift.argmax()])/2).astype(int)
    fig,axs=plt.subplots(2,3,figsize=(10.8,7.6),facecolor='#0e1d2b')
    plt.subplots_adjust(left=.04,right=.96,top=.876,bottom=.058,hspace=.04,wspace=.025)
    fig.text(.04,.952,'Left hemisphere    /    sub-10159',color='white',weight='bold',fontsize=15)
    fig.text(.04,.916,'Same T1w slices near the largest white-surface displacement',color='#adc1d3',fontsize=10)
    fig.text(.69,.946,'White surface',color='#00e5dd',fontsize=11)
    fig.text(.845,.946,'Pial surface',color='#ffb454',fontsize=11)
    for row,axis in enumerate([2,0]):
        coord=anchor[axis]
        x,y=np.delete(anchor,axis)
        if axis==0:x,y=y,x
        for col,pair in enumerate(pairs):
            ax=axs[row,col]
            slice2d=np.take(data,coord,axis=axis)
            ax.imshow(slice2d if axis==0 else slice2d.T,cmap='gray',vmin=0,vmax=np.percentile(data[::2,::2,::2],99.9),origin='lower',interpolation='bilinear')
            for (verts,faces),color in zip(pair,('#00e5dd','#ffb454')):
                sections=plane_segments(verts,faces,axis,coord)
                if axis==0:sections=sections[...,::-1]
                ax.add_collection(LineCollection(sections,colors=color,linewidths=1.05))
            ax.set_xlim((x-19,x+19) if axis==0 else (x+19,x-19))
            ax.set_ylim(y+19,y-19)
            if row==0:ax.set_title(['FreeSurfer 8.2.0','FNIT  /  main','FNIT  /  revised'][col],loc='left',color='white',fontsize=11)
            if col==0:ax.text(.035,.037,('Coronal' if axis==2 else 'Sagittal')+f'   {coord}',transform=ax.transAxes,color='white',fontsize=9,bbox=dict(fc='#0e1d2b',alpha=.85,ec='none',pad=3))
            if col==2:ax.plot([.79,.79+5/38],[.08,.08],transform=ax.transAxes,color='white',lw=1.8)
            ax.set_axis_off()
    fig.text(.04,.019,'Native LIA voxels    /    field of view 38 mm    /    scale bar 5 mm',color='#adc1d3',fontsize=9)
    fig.savefig(output,dpi=155)
    print('anchor',anchor,'max',shift.max())
if __name__=='__main__':
    draw(*[Path(x) for x in sys.argv[1:]])
