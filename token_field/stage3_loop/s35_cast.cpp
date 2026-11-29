// Read-only local dense view of the sealed dev field. March distances and
// crossing refinement follow first_return.cpp, including partially supported midpoints.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
struct Grid {
    int lo[3], size, ntiles;
    double h;
    std::vector<double> value;
    std::vector<uint8_t> code, active;
    int at(int x,int y,int z) const { return (x*size+y)*size+z; }
    int tile(int x,int y,int z) const { return ((x/8)*ntiles+y/8)*ntiles+z/8; }
    Grid(const int *low,int width,double step,int n,const int64_t *keys,
         const int64_t *ids,const double *const *slabs):
       size(width),ntiles(width/8),h(step),value(size*size*size),code(value.size()),
       active(ntiles*ntiles*ntiles) {
        std::copy(low,low+3,lo);
        std::vector<uint8_t> occupied(value.size());
        for(int k=0;k<n;++k){
            int base[3];
            for(int j=0;j<3;++j)
                base[j]=int((keys[k]>>(40-20*j))&1048575)-(1<<19)-lo[j];
            if(*std::min_element(base,base+3)<0 || *std::max_element(base,base+3)>=size)continue;
            const double *src=slabs[ids[k]/128]+2*(ids[k]%128)*512;
            for(int x=0;x<8;++x)for(int y=0;y<8;++y)for(int z=0;z<8;++z){
                int a=at(base[0]+x,base[1]+y,base[2]+z), b=2*((x*8+y)*8+z);
                if(src[b+1]>0){occupied[a]=1;value[a]=src[b]/std::max(src[b+1],1e-12);}
            }
        }
        for(int x=0;x<size-1;++x)for(int y=0;y<size-1;++y)for(int z=0;z<size-1;++z){
            int a=at(x,y,z);
            if(!occupied[a])continue;
            bool all=true,pos=true,neg=true;
            for(int k=0;k<8;++k){
                int p=a+(k&1)*size*size+((k>>1)&1)*size+(k>>2);
                all=all&&occupied[p];pos=pos&&value[p]>0;neg=neg&&value[p]<=0;
            }
            if(all){ code[a]=pos?1:neg?2:3;active[tile(x,y,z)]=1; }
        }
    }
    double interpolate(int a,const double *u) const {
        double f=0;
        for(int k=0;k<8;++k){
            int x=k&1,y=(k>>1)&1,z=k>>2;
            f+=(x?u[0]:1-u[0])*(y?u[1]:1-u[1])*(z?u[2]:1-u[2])*value[a+x*size*size+y*size+z];
        }
        return f;
    }
    int address(const double *o,const double *d,double t,int *p,double *u) const {
        for(int i=0;i<3;++i){
            double c=(o[i]+d[i]*t)/h, f=std::floor(c);
            p[i]=int(f)-lo[i];u[i]=c-f;
            if(p[i]<0||p[i]+1>=size)return -1;
        }
        return at(p[0],p[1],p[2]);
    }
    bool cast(const double *o,const double *d,double rho,double &pred,uint8_t &free) const {
        const double near=.7,step=.5*h,inc=(near+step)-near;
        const int samples=int(std::ceil((30.+1e-9-near)/step));
        bool prevpos=false;
        int p[3];double u[3];pred=std::numeric_limits<double>::quiet_NaN();free=0;
        for(int j=0;j<samples;++j){
            double t=near+j*inc;int a=address(o,d,t,p,u);
            if(a<0)return false;
            if(!active[tile(p[0],p[1],p[2])]){
                prevpos=false;
                double jump=100.;
                for(int i=0;i<3;++i)if(d[i]!=0){
                    int edge=lo[i]+8*(p[i]/8+(d[i]>0));
                    jump=std::min(jump,((edge*h-o[i])/d[i])-t);
                }
                j+=std::max(0,int(std::floor(jump/inc))-1);
                continue;
            }
            int cls=code[a];bool positive=(cls==1)||(cls==3&&interpolate(a,u)>0);
            if(prevpos&&cls&&!positive){
                double left=near+(j-1)*inc,right=t;
                for(int k=0;k<3;++k){
                    double mid=.5*(left+right);
                    int b=address(o,d,mid,p,u);if(b<0)return false;
                    if(interpolate(b,u)>0)left=mid;else right=mid;
                }
                pred=.5*(left+right);return true;
            }
            prevpos=positive;
        }
        int a=address(o,d,rho,p,u);if(a<0)return false;
        free=code[a]&&interpolate(a,u)>h;
        return true;
    }
};
extern "C" {
void *dev_grid(const int*lo,int width,double h,int n,const int64_t*keys,const int64_t*ids,const double*const*slabs){
    return new Grid(lo,width,h,n,keys,ids,slabs);
}
void dev_release(Grid *g){delete g;}
int dev_cast(Grid *g,int n,const double*o,const double*d,const double*r,double*pred,uint8_t*free){
    for(int k=0;k<n;++k)if(!g->cast(o+3*k,d+3*k,r[k],pred[k],free[k]))return 0;
    return 1;
}
}
