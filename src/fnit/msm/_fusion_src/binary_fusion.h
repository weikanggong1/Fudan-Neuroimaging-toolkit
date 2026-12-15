#pragma once

// FNIT binary move solver for the quadratic pseudo-Boolean energy
//   constant + sum_i unary[i]*x_i + sum_k weight[k]*x_{u[k]}*x_{v[k]}.
// Specializes the primal-dual move schedule of Komodakis et al. (CVPR 2007)
// to two labels. A single CSR layout is shared by both residual networks.
// All numeric inputs and residuals are double; this implementation uses no
// external graph library. Node indices include the HOCR auxiliary variables.

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace fnit_binary {

struct Term {
    int first, second;
    double coefficient;
};

struct Incidence {
    const std::vector<Term>& pairs;
    std::vector<int> start;
    std::vector<int> sides;  // low bit selects the endpoint at which the side starts

    Incidence(int n, const std::vector<Term>& p): pairs(p), start(size_t(n)+1) {
        if (p.size() > size_t(std::numeric_limits<int>::max()/2))
            throw std::length_error("binary fusion graph exceeds index range");
        for (const Term& t : p) {
            ++start[t.first];
            ++start[t.second];
        }
        int count = 0;
        for (int& end : start) end = (count += end);
        sides.resize(count);
        // Prefix cursors become row starts. Descending insertion keeps
        // reduction order for arithmetic and reverse order for cut ties.
        for (int k = int(p.size()); k-- > 0;) {
            sides[--start[p[k].first]] = 2*k;
            sides[--start[p[k].second]] = 2*k+1;
        }
    }

    int to(int side) const {
        auto& pair = pairs[side >> 1];
        return (side & 1) ? pair.first : pair.second;
    }
};

// Source-only augmenting forest. A negative terminal is a demand vertex:
// no incoming tree or auxiliary super-node storage is needed for sinks.
class Cut {
public:
    enum Link : int { Supply=-1, Demand=-2, Free=-3, Detached=-4 };
    struct Site {
        double potential=0, excess=0;
        int link=Free, depth=0, generation=0;
        int penalty_step=-1;
        bool pending=false;
        bool reached() const { return link>=Supply; }
    };
    struct Residual {
        double multiplier=0, limit=0;
        double remaining[2]{};
        double dual() const { return (multiplier + limit) - remaining[0]; }
    };
    std::vector<Site> sites;
    std::vector<Residual> edges;
    const Incidence& mesh;

private:
    std::vector<int> queue, severed, repair;
    int generation=0;

    double& capacity(int side) {
        return edges[side>>1].remaining[side & 1];
    }

    void enqueue(int i) {
        if (!sites[i].pending) {
            sites[i].pending=true;
            queue.push_back(i);
        }
    }

    // Cache distances only within the current augmentation. A path to another
    // detached subtree is not yet a route to a positive terminal.
    int distance(int i) {
        int v=i, length=0;
        while (sites[v].generation != generation) {
            const int p=sites[v].link;
            if (p < Supply) return -1;
            ++length;
            if (p==Supply) break;
            v=mesh.to(p);
        }
        if (sites[v].generation==generation) length+=sites[v].depth;
        int d=length;
        while (sites[i].generation != generation) {
            auto& s=sites[i];
            s.generation=generation;
            s.depth=d--;
            if (s.link==Supply) break;
            i=mesh.to(s.link);
        }
        return length;
    }

    void reconnect(int i) {
        int nearest=std::numeric_limits<int>::max(), link=Free;
        const int lo=mesh.start[i], hi=mesh.start[i+1];
        for (int j=hi; j-- > lo;) {
            const int arc=mesh.sides[j];
            if (capacity(arc^1)==0) continue;
            const int v=mesh.to(arc);
            if (sites[v].link < Supply) continue;
            const int d=distance(v);
            if (d>=0 && d<nearest) {
                link=arc;
                nearest=d;
            }
        }
        Site& root=sites[i];
        root.link=link;
        if (link!=Free) {
            root.depth=nearest+1;
            root.generation=generation;
            return;
        }
        root.generation=0;
        for (int j=hi; j-- > lo;) {
            const int a=mesh.sides[j], v=mesh.to(a);
            auto& other=sites[v];
            if (other.link==Demand || other.link==Free) continue;
            if (capacity(a^1)!=0) enqueue(v);
            if (other.link==(a^1)) {
                other.link=Detached;
                repair.push_back(v);
            }
        }
    }

    double send(int outgoing, int sink) {
        // Walk the route from sink to root. The first edge enters demand
        // directly; all other arcs on the route support tree links.
        int v=mesh.to(outgoing^1);
        double value=capacity(outgoing);
        while (sites[v].link>=0) {
            int p=sites[v].link;
            value=std::min(value,capacity(p^1));
            v=mesh.to(p);
        }
        value=std::min(value,sites[v].excess);
        value=std::min(value,-sites[sink].excess);
        auto& end=sites[sink];
        end.excess+=value;
        if (end.excess==0) end.link=Free;
        int a=outgoing;
        for (;;) {
            capacity(a)-=value;
            capacity(a^1)+=value;
            int u=mesh.to(a^1);
            int p=sites[u].link;
            if (p==Supply) {
                sites[u].excess-=value;
                if (sites[u].excess==0) severed.push_back(u);
                break;
            }
            a=p^1;
            if (capacity(a)==value) severed.push_back(u);
        }
        for (int root : severed) sites[root].link=Detached;
        // Repair each branch root first, then visit disconnected children
        // breadth first, before trying a second branch on the same path.
        while (!severed.empty()) {
            repair.clear();
            repair.push_back(severed.back());
            severed.pop_back();
            for (size_t j=0; j<repair.size(); ++j) reconnect(repair[j]);
        }
        return value;
    }

public:
    Cut(const Incidence& layout):sites(layout.start.size()-1),edges(layout.pairs.size()),mesh(layout) {
        queue.reserve(sites.size());
    }

    void seed(int i) {
        auto& s=sites[i];
        s.link=s.excess>0 ? Supply : (s.excess<0 ? Demand : Free);
        s.depth=1;
        if (s.link==Supply) enqueue(i);
    }

    void rebuild() {
        generation=0;
        for (int i=0; i<int(sites.size()); ++i) {
            sites[i].generation=0;
            seed(i);
        }
    }

    double discharge() {
        // Only the initial stopping test uses the legacy rounded flow
        // total. Individual capacities, terminal updates and costs stay FP64.
        float transported=0;
        for (size_t j=0; j<queue.size(); ++j) {
            const int i=queue[j];
            auto& source=sites[i];
            while (source.reached()) {
                int bridge=-1;
                for (int k=mesh.start[i+1]; k-- > mesh.start[i];) {
                    const int a=mesh.sides[k];
                    if (capacity(a)==0) continue;
                    const int v=mesh.to(a);
                    auto& target=sites[v];
                    if (target.link==Demand) {
                        bridge=a;
                        break;
                    }
                    const bool missing=target.link==Free;
                    if (missing || (target.generation<=source.generation && target.depth>source.depth)) {
                        target.link=a^1;
                        target.generation=source.generation;
                        target.depth=source.depth+1;
                        if (missing) enqueue(v);
                    }
                }
                ++generation;
                if (bridge<0) break;
                transported=static_cast<float>(double(transported)+send(bridge,mesh.to(bridge)));
            }
            source.pending=false;
        }
        queue.clear();
        return transported;
    }
};

class BinaryMove {
    struct State {
        double height=0;
        int last_change=-1;
        bool one=false, tracked=false;
    };
    Incidence mesh;
    std::vector<State> x;
    Cut zero, one;
    double energy;
    int last_decrease=-1;
    std::vector<int> active;
    std::vector<int> touched;
    std::vector<int> marked;

    // A positive product is not submodular. Its graph relaxation charges
    // the second vertex. Recover that charge on a separated incoming edge
    // in the original pair accumulation order.
    void accept(int i, Cut& plane, int step) {
        auto& v=plane.sites[i];
        auto& p=x[i];
        if (v.penalty_step>p.last_change) {
            double correction=0;
            for (int j=mesh.start[i]; j<mesh.start[i+1]; ++j) {
                const int id=mesh.sides[j];
                if (!(id&1)) continue;
                const int k=id>>1;
                const auto& t=mesh.pairs[k];
                if (t.coefficient<=0 || plane.sites[t.first].reached()) continue;
                plane.edges[k].multiplier+=t.coefficient;
                plane.sites[t.first].excess-=t.coefficient;
                if (step==1) {
                    p.height-=t.coefficient;
                    energy-=t.coefficient;
                } else correction+=t.coefficient;
            }
            v.excess+=correction;
        }
        p.one=(step&1)!=0;
        p.last_change=step;
        p.height-=v.excess;
        if (step==1) v.excess=0;
        else {
            energy-=v.excess;
            if (!p.tracked) {
                p.tracked=true;
                active.push_back(i);
            }
        }
    }

    void initialize() {
        // The all-zero move is the identity. The first one-move has a
        // directed attractive capacity -q for q<0. Keep the two sums
        // separate to preserve the FP64 reference arithmetic near ties.
        for (const auto& t : mesh.pairs)
            one.sites[t.first].potential+=t.coefficient;
        for (size_t k=0; k<mesh.pairs.size(); ++k) {
            const auto& t=mesh.pairs[k];
            auto& e=one.edges[k];
            if (t.coefficient>0) {
                one.sites[t.first].potential-=t.coefficient;
                one.sites[t.second].potential+=t.coefficient;
                one.sites[t.second].penalty_step=1;
            } else {
                e.multiplier=t.coefficient;
                e.limit=e.remaining[0]=-t.coefficient;
            }
        }
        double budget=0;
        for (int i=0; i<int(x.size()); ++i) {
            auto& s=one.sites[i];
            s.excess=x[i].height-s.potential;
            if (s.excess>0) budget+=s.excess;
        }
        one.rebuild();
        const double slack=budget-one.discharge();
        energy-=slack;
        if (slack>0) last_decrease=1;
        for (int i=0; i<int(x.size()); ++i) {
            if (one.sites[i].reached()) accept(i,one,1);
            one.sites[i].potential=x[i].height;
        }
    }

    void adjust(int i, Cut& graph) {
        auto& v=graph.sites[i];
        if (v.potential!=x[i].height) {
            v.excess=x[i].height-(v.potential-v.excess);
            v.potential=x[i].height;
        }
    }

    // Reparameterize a single product using the dual on the opposite
    // plane. Return whether any capacity was moved to a terminal.
    bool reprice(int k, Cut& plane, const Cut& opposite, int step) {
        const auto& t=mesh.pairs[k];
        auto& e=plane.edges[k];
        const bool to_one=(step&1)!=0;
        if (x[t.first].one==to_one || x[t.second].one==to_one) {
            e.multiplier+=e.limit-e.remaining[0];
            e.limit=e.remaining[0]=e.remaining[1]=0;
            return false;
        }
        const double left=e.dual();
        const double right=(to_one ? 0.0 : t.coefficient)-opposite.edges[k].dual();
        const double share=-(left+right);
        const double available=-t.coefficient;
        if (share>=0 && share<=available) {
            e.multiplier=left;
            e.limit=e.remaining[0]=share;
            e.remaining[1]=available-share;
            return false;
        }
        e.multiplier=left+share;
        e.limit=e.remaining[0]=0;
        e.remaining[1]=std::max(available,0.0);
        plane.sites[t.first].excess-=share;
        plane.sites[t.second].excess+=share;
        if (available<0) plane.sites[t.second].penalty_step=step;
        return true;
    }

    void dense(int step, Cut& plane, const Cut& opposite) {
        for (int k=0; k<int(mesh.pairs.size()); ++k) {
            const auto& t=mesh.pairs[k];
            if (std::max(x[t.first].last_change,x[t.second].last_change)<step-2) continue;
            adjust(t.first,plane);
            adjust(t.second,plane);
            reprice(k,plane,opposite,step);
        }
        plane.rebuild();
        plane.discharge();
        for (int i=0; i<int(x.size()); ++i)
            if (plane.sites[i].reached()) accept(i,plane,step);
    }

    void local(int step, Cut& plane, const Cut& opposite) {
        // Later updates can be confined to the two most recent move
        // frontiers. A stable vector records insertion order across sweeps.
        size_t count=0;
        for (int i : active) {
            if (x[i].last_change<step-2) x[i].tracked=false;
            else {
                active[count++]=i;
                adjust(i,plane);
            }
        }
        active.resize(count);
        std::vector<int> halo, roots, tree;
        auto restart=[&](int i) {
            plane.seed(i);
            if (plane.sites[i].link==Cut::Supply) roots.push_back(i);
        };
        for (auto it=active.rbegin(); it!=active.rend(); ++it) {
            const int i=*it;
            for (int j=mesh.start[i]; j<mesh.start[i+1]; ++j) {
                const int a=mesh.sides[j];
                const int k=a>>1;
                if (touched[k]==step) continue;
                touched[k]=step;
                if (reprice(k,plane,opposite,step)) {
                    const int u=mesh.to(a);
                    if (!x[u].tracked && marked[u]!=step) {
                        marked[u]=step;
                        halo.push_back(u);
                    }
                }
            }
            restart(i);
        }
        for (auto it=halo.rbegin(); it!=halo.rend(); ++it) restart(*it);
        plane.discharge();
        for (auto it=roots.rbegin(); it!=roots.rend(); ++it)
            if (plane.sites[*it].link==Cut::Supply) tree.push_back(*it);
        for (size_t k=0; k<tree.size(); ++k) {
            const int i=tree[k];
            accept(i,plane,step);
            for (int j=mesh.start[i+1]; j-- > mesh.start[i];) {
                int a=mesh.sides[j], child=mesh.to(a);
                if (plane.sites[child].link==(a^1)) tree.push_back(child);
            }
        }
    }

public:
    BinaryMove(int n, const std::vector<Term>& linear, const std::vector<Term>& quadratic, double offset):
        mesh(n,quadratic),x(n),zero(mesh),one(mesh),energy(offset),touched(quadratic.size()),marked(n) {
        for (auto& t : linear) one.sites[t.first].potential+=t.coefficient;
        zero.sites[0].potential=x[0].height=offset;
        one.sites[0].potential+=offset;
    }

    std::string solve(int vertices) {
        double prior=energy;
        initialize();
        for (int pair=1; pair<5 && energy<prior; ++pair) {
            prior=energy;
            for (int a=0; a<2; ++a) {
                const int step=2*pair+a;
                if (last_decrease<step-2) break;
                const double before=energy;
                Cut& update=a ? one : zero;
                const Cut& other=a ? zero : one;
                if (pair==1) dense(step,update,other);
                else local(step,update,other);
                if (energy<before) last_decrease=step;
            }
        }
        std::string result(vertices,'\0');
        for (int i=0; i<vertices; ++i) result[i]=static_cast<char>(x[i].one);
        return result;
    }
};

} // namespace fnit_binary
