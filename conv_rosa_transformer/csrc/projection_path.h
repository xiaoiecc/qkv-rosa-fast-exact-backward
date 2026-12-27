#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <set>
#include <unordered_map>
#include <vector>

// Incremental longest-suffix winners along an affine Q/K/V segment.
// See docs/projection-path.md for the affected-row argument.
namespace rosa_path {
using Word = uint64_t;

struct Lists {
    std::vector<int> next, prev;
    explicit Lists(int n) : next(n,-1), prev(n,-1) {}
    void link(int &head, int i) {
        prev[i] = -1;
        next[i] = head;
        if (head >= 0) prev[head] = i;
        head = i;
    }
    void unlink(int &head, int i) {
        if (prev[i] < 0) head = next[i];
        else next[prev[i]] = next[i];
        if (next[i] >= 0) prev[next[i]] = prev[i];
    }
};

struct Posting : Lists {
    std::unordered_map<Word,int> by_word;
    explicit Posting(int n) : Lists(n) {}
    void insert(Word w, int i) { link(by_word.emplace(w,-1).first->second,i); }
    void erase(Word w, int i) {
        auto it = by_word.find(w);
        unlink(it->second,i);
        if (it->second < 0) by_word.erase(it);
    }
    int first(Word w) const {
        const auto it = by_word.find(w);
        return it == by_word.end() ? -1 : it->second;
    }
};

struct Event {
    double time;
    int column, side;
    Word mask;
    bool operator<(const Event &e) const {
        if (time != e.time) return time < e.time;
        if (column != e.column) return column < e.column;
        return side < e.side;
    }
};

struct Stream {
    int n,b,depth=1;
    std::vector<Word> z[3], packed[2], masks;
    Posting q,k;
    std::vector<Posting> watch;
    std::vector<std::set<std::pair<Word,int>>> short_k;
    Lists readers;
    std::vector<int> route,head,level;
    std::vector<Word> watched;

    Stream(int n,int b) : n(n),b(b),q(n),k(n),readers(n),
                          route(n,-1),head(n,-1),level(n),watched(n) {
        while(depth*b<31 && (1<<(depth*b))<n) ++depth;
        for(auto &a:z) a.resize(n);
        for(auto &a:packed) a.resize(n);
        for(int i=0;i<=depth;++i) {
            masks.push_back(i*b==64 ? ~Word(0) : (Word(1)<<(i*b))-1);
            if(i<depth) watch.emplace_back(n);
        }
        short_k.resize(depth);
    }
    void append(int t) {
        for(int h=0;h<2;++h) {
            Word p=z[h][t];
            if(t && depth>1) p|=(packed[h][t-1]<<b)&masks[depth];
            packed[h][t]=p;
            if(t+1>=depth) (h?k:q).insert(p,t);
        }
        for(int a=1;a<depth && a<=t+1;++a)
            short_k[a].emplace(packed[1][t]&masks[a],t);
        refresh(t);
    }
    void refresh(int t) {
        int length=0, best=-1;
        Word code=packed[0][t];
        if(t>=depth) for(int j=k.first(code);j>=0;j=k.next[j]) {
            if(j>=t || j+1<length) continue;
            int d=depth;
            while(d<=j && z[0][t-d]==z[1][j-d]) ++d;
            if(d>length || (d==length && j>best)) { length=d; best=j; }
            if(length==t) break;
        }
        for(int a=std::min(depth-1,t);best<0 && a>0;--a) {
            const Word key=code&masks[a];
            auto it=short_k[a].lower_bound({key,t});
            if(it!=short_k[a].begin() && (--it)->first==key) {
                best=it->second;
                length=a;
            }
        }
        // Store each short query once, at the minimum depth a challenger
        // has to tie. A miss watches its first symbol.
        int h=std::max(1,std::min(length,depth));
        Word prefix=code&masks[h];
        if(level[t]!=h || watched[t]!=prefix) {
            if(level[t] && level[t]<depth) watch[level[t]].erase(watched[t],t);
            if(h<depth) watch[h].insert(prefix,t);
            watched[t]=prefix;
            level[t]=h;
        }
        if(route[t]!=best) {
            if(route[t]>=0) readers.unlink(head[route[t]+1],t);
            if(best>=0) readers.link(head[best+1],t);
            route[t]=best;
        }
    }

    template<class Mark> void flip(int side,int p,Word mask,Mark mark) {
        z[side][p]^=mask;
        if(side==2) {
            for(int t=head[p];t>=0;t=readers.next[t]) mark(t);
            return;
        }
        Posting &mine=side?k:q;
        for(int d=0;d<depth && p+d<n;++d) {
            int r=p+d;
            Word &old=packed[side][r];
            Word now=old^(mask<<(d*b));
            if(!side) {
                if(depth>1 || k.first(old)>=0 || k.first(now)>=0) mark(r);
            }
            else {
                // If the changed symbol has age d, at least d newer
                // symbols must agree. Thus even before this edit the
                // winning length was >= d. Include equality: the new
                // challenger may have just extended a losing tie.
                for(int a=std::max(1,d);a<=depth && a<=r+1;++a) {
                    auto &list=a==depth?q:watch[a];
                    auto visit=[&](Word key) {
                        for(int t=list.first(key);t>=0;t=list.next[t])
                            if(t>r && (a>d || z[0][t-d]==z[1][p])) mark(t);
                    };
                    visit(old&masks[a]);
                    if(a>d) visit(now&masks[a]);
                    if(a>d && a<depth) {
                        short_k[a].erase({old&masks[a],r});
                        short_k[a].emplace(now&masks[a],r);
                    }
                }
            }
            if(r+1>=depth) {mine.erase(old,r);mine.insert(now,r);}
            old=now;
        }
        // Older influences must cross an entire matching block. Both
        // full-block lists are live even inside simultaneous edits.
        int r=p+depth;
        if(r>=n) return;
        const Posting &other=side?q:k;
        for(int j=other.first(packed[side][r]);j>=0;j=other.next[j]) {
            int t=side?j:r, e=side?r:j;
            if(t<=e || j<depth) continue;
            Word partner=z[1-side][j-depth];
            if(partner!=z[side][p] && partner!=(z[side][p]^mask)) continue;
            do {mark(t); ++t; ++e;} while(t<n && z[0][t]==z[1][e]);
        }
    }
};

inline void encode(int8_t *out,int bits,int r, Word v) {
    for(int j=0;j<bits;++j) out[j]=r<0?0:2*int((v>>j)&1)-1;
}

// Input [3,B,T,C]. A record is a new whole pre-embedding row after
// one simultaneous event. Its predecessor is another record for that row.
inline int trace(int batch,int n,int c,int bits,const float *start,const float *end,
                 int capacity,double *time,int32_t *rows,int32_t *prev,int8_t *out,int64_t *counts) {
    const int groups=c/bits, base=batch*n, cells=base*c;
    std::vector<Event> events;
    std::vector<Stream> streams;
    streams.reserve(batch*groups);
    std::vector<int> last(base);
    std::vector<char> dirty(base*groups);
    std::vector<int> work;
    for(int row=0;row<base;++row) { last[row]=rows[row]=row; prev[row]=-1; time[row]=0; }
    for(int s=0;s<batch*groups;++s) {
        streams.emplace_back(n,bits);
        auto &a=streams.back();
        for(int t=0;t<n;++t) {
            const int off=(s/groups*n+t)*c+(s%groups)*bits;
            for(int h=0;h<3;++h) for(int j=0;j<bits;++j) {
                int u=off+h*cells+j;
                double x=start[u], y=end[u];
                if(!std::isfinite(x) || !std::isfinite(y)) return -2;
                Word mask=Word(1)<<j;
                if(x>0) a.z[h][t]|=mask;
                if((x>0)!=(y>0))
                    events.push_back({std::abs(x)/(std::abs(x)+std::abs(y)),s*n+t,h,mask});
            }
            a.append(t);
            int r=a.route[t];
            encode(out+off,bits,r,a.z[2][r+1]);
        }
    }
    std::sort(events.begin(),events.end());
    int total=base;
    counts[0]=events.size();
    counts[1]=counts[2]=0;
    for(size_t i=0;i<events.size();) {
        const double when=events[i].time;
        const int first=total;
        ++counts[1];
        work.clear();
        do {
            Event e=events[i++];
            while(i<events.size() && events[i].time==when &&
                  events[i].column==e.column && events[i].side==e.side)
                e.mask|=events[i++].mask;
            int s=e.column/n,p=e.column%n;
            auto &a=streams[s];
            auto mark=[&](int t){
                int u=s*n+t;
                if(!dirty[u]) {dirty[u]=1; work.push_back(u);}
            };
            a.flip(e.side,p,e.mask,mark);
        } while(i<events.size() && events[i].time==when);
        counts[2]+=work.size();
        for(int u:work) {
            dirty[u]=0;
            int s=u/n,t=u%n,row=s/groups*n+t,off=(s%groups)*bits;
            auto &a=streams[s];
            a.refresh(t);
            int r=a.route[t], old=last[row];
            int8_t value[64];
            encode(value,bits,r,a.z[2][r+1]);
            if(!std::memcmp(out+size_t(old)*c+off,value,bits)) continue;
            if(old<first) {
                if(total==capacity) return 0;
                rows[total]=row; prev[total]=old; time[total]=when;
                std::memcpy(out+size_t(total)*c,out+size_t(old)*c,c);
                last[row]=total++;
            }
            std::memcpy(out+size_t(last[row])*c+off,value,bits);
        }
    }
    return total;
}
} // namespace rosa_path
