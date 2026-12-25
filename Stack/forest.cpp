// Deterministic surface extraction from an ordered stack of recto responses.
// Input Z, transverse, depth as tightly packed uint8. Output labels and subvoxel depths.
#include <unordered_set>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdint>
using namespace std;
struct Node{int cell;float y,sx,sz,q;int parent,end,next,n;};
struct Edge{int a,b;};
struct Stack {
 unordered_set<uint64_t> conflicts;
 int R,C,D;vector<Node> v;vector<int> off; vector<vector<Edge>> bins;
 int root(int a){while(v[a].parent!=a){v[a].parent=v[v[a].parent].parent;a=v[a].parent;}return a;}
 bool join(int a,int b){
   a=root(a);b=root(b); if(a==b)return true;
   if(v[a].n<v[b].n)swap(a,b);
   uint64_t tag=(uint64_t(min(a,b))<<32)|uint32_t(max(a,b));
   if(v[b].n>40&&conflicts.count(tag))return false;
   // Enforce a single sheet depth for every raster location in a component.
   for(int z=b;z!=-1;z=v[z].next){
     int p=v[z].cell;for(int k=off[p];k<off[p+1];k++)if(root(k)==a){if(v[b].n>40)conflicts.insert(tag);return false;}
   }
   v[b].parent=a;v[v[a].end].next=b;v[a].end=v[b].end;v[a].n+=v[b].n;return true;
 }
 int nearest(int p,float y){
    int lo=off[p],hi=off[p+1];if(lo==hi)return -1;
    while(hi-lo>1){int m=(lo+hi)/2;if(v[m].y<y)lo=m;else hi=m;}
    if(hi!=off[p+1]&&fabs(v[hi].y-y)<fabs(v[lo].y-y))return hi;
    return lo;
 }
 float slope(int p,int a,int dc,int dr,float &q){
   float s=0,tot=0,vals[2]={0,0};int n=0;
   int c=p%C,r=p/C;
   for(int dir:{-1,1}){
    if(c+dir*dc<0||c+dir*dc>=C||r+dir*dr<0||r+dir*dr>=R)continue;
    int b=nearest(p+dir*(dr*C+dc),v[a].y);
    if(b>=0&&abs(v[b].y-v[a].y)<6){
     float h=(v[b].y-v[a].y)*dir;vals[n++]=h;s+=h;tot+=1;
    }
   }
   q+=n==2?min(3.f,abs(vals[0]-vals[1])):2;
   return s/max(1.f,tot);
 }
 void build(int skip){
   bins.resize(260);
   for(int r=0;r<R;r++)for(int c=0;c<C;c++){
     int p=r*C+c;
     for(int a=off[p];a<off[p+1];a++){
       Node &u=v[a];
       for(int i=0;i<(skip?8:2);i++){
         const int dc[]={1,0,1,-1,2,0,3,0},dr[]={0,1,1,1,0,2,0,3};
         int x=dc[i],z=dr[i];if(c+x<0||c+x>=C||r+z>=R)continue;
         int t=p+z*C+x;
         float du=u.sx*x+u.sz*z;
         int b=nearest(t,u.y+du);if(b<0)continue;
         Node &w=v[b];float dv=w.sx*x+w.sz*z;
         if(nearest(p,w.y-dv)!=a)continue;
         float dh=w.y-u.y;
         float d=sqrtf(float(x*x+z*z));
         if(abs(dh)>6.5f*d)continue;
         if(i>=4){
          int mid=nearest(p+(x?1:C),u.y+du/d);
          if(mid>=0 && abs(v[mid].y-(u.y+du/d))<2)continue;
         }
         float score=(abs(dh-du)+abs(dh-dv))*.45f/d+.28f*(abs(w.sx-u.sx)+abs(w.sz-u.sz))+.25f*(u.q+w.q)+.12f*abs(dh)/d+(i<2?0:i<4?.6f:2.f);
         int k=int(score*32);if(k<260)bins[k].push_back({a,b});
       }
     }
   }
 }
};
extern "C" int solve(const uint8_t* buf,int R,int C,int D,int maxn,int mode,float limit,int* outcell,float* depth,int* group){
 Stack st;st.R=R;st.C=C;st.D=D;
 auto&v=st.v;auto&off=st.off;v.reserve(maxn);
 for(int p=0;p<R*C;p++){
    off.push_back(v.size());const uint8_t* x=buf+size_t(p)*D;
    int a=0;
    while(a<D){
      if(x[a]<128){a++;continue;}
      int b=a;float w=0,y=0;while(b<D&&x[b]>=128){w+=x[b];y+=x[b]*b;b++;}
      int id=v.size();if(id>=maxn)return -1;
      if(a>0&&b<D&&b-a<=14)v.push_back({p,y/w,0,0,.6f*max(0,b-a-6),id,id,-1,1});
      a=b;
    }
 }
 off.push_back(v.size());
 for(int a=0;a<int(v.size());a++){
   auto&u=v[a];u.sx=st.slope(u.cell,a,1,0,u.q);u.sz=st.slope(u.cell,a,0,1,u.q);
 }
 if(mode==0 || mode==3){
  st.bins.resize(20);
  // Baseline: local nearest association with a four-voxel tolerance.
  for(int a=0;a<int(v.size());a++){
   int p=v[a].cell;for(int t:{p+1,p+C})if(t<R*C&&(t!=p+1||t%C)){
    int b=st.nearest(t,v[a].y);if(b>=0&&abs(v[b].y-v[a].y)<=4&&st.nearest(p,v[b].y)==a){if(mode==0)st.join(a,b);else st.bins[int(4*abs(v[b].y-v[a].y))].push_back({a,b});}
   }
  }
  if(mode==3)for(auto&bin:st.bins)for(auto e:bin)st.join(e.a,e.b);
 }else{
  st.build(mode==2);
  for(int k=0;k<min(260,int(limit*32));k++)for(auto e:st.bins[k])st.join(e.a,e.b);
 }
 for(int a=0;a<int(v.size());a++){outcell[a]=v[a].cell;depth[a]=v[a].y;group[a]=st.root(a);}
 return v.size();
}
