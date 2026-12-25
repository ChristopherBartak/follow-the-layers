// Invert each bilinear quad independently, keeping unobserved pixels clear.
#include <algorithm>
#include <cmath>
#include <cstdint>
using namespace std;
extern "C" int raster(int n,int stride,int rows,int cols,const int *idx,const float *Y,const float *X,const uint8_t *tiles,uint8_t *out,uint8_t *valid){
 int conflicts=0;
 for(int k=0;k<n;k++){
  int f=idx[k],g=f+stride;
  double y=Y[f],x=X[f],a=Y[g]-y,b=Y[f+1]-y,c=Y[g+1]-a-b-y,d=X[g]-x,e=X[f+1]-x,h=X[g+1]-d-e-x;
  int top=max(0,(int)floor(min({y,y+a,y+b,y+a+b+c}))),left=max(0,(int)floor(min({x,x+d,x+e,x+d+e+h})));
  int bot=min(rows-1,(int)ceil(max({y,y+a,y+b,y+a+b+c}))),right=min(cols-1,(int)ceil(max({x,x+d,x+e,x+d+e+h})));
  for(int r=top;r<=bot;r++)for(int j=left;j<=right;j++){
   double u=.5,v=.5;
   for(int t=0;t<4;t++){
    double dy=r-y-a*u-b*v-c*u*v,dx=j-x-d*u-e*v-h*u*v;
    double p=a+c*v,q=b+c*u,s=d+h*v,l=e+h*u,det=p*l-q*s;
    if(det<=1.e-7){u=-1;break;}
    u+=(l*dy-q*dx)/det;v+=(p*dx-s*dy)/det;
   }
   if(u<0||u>=1||v<0||v>=1)continue;
   if(fabs(y+a*u+b*v+c*u*v-r)>.01||fabs(x+d*u+e*v+h*u*v-j)>.01)continue;
   int i=r*cols+j;
   if(valid[i]){conflicts++;continue;}
   const uint8_t *t=tiles+36*k;
   int iu=min(5,int(u*6+.5)),iv=min(5,int(v*6+.5));
   out[i]=t[iu*6+iv];valid[i]=1;
  }
 }
 return conflicts;
}
