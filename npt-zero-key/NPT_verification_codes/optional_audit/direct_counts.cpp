// Direct entry evaluator, using fixed output colours and a 2x2 transportation count.
#include <array>
#include <vector>
#include <iostream>
#include <fstream>
#include <string>
#include <algorithm>
#include <cassert>
#include <cstdint>
using namespace std; using V=array<int,3>; using Z=__int128_t;
long long fact[13]; long long multin[13][13][13];
struct Row {V a,b; int x,y;};
struct Diagram {int n[2][2]{}; vector<pair<int,int>> out; long long d,t;};
long long entry(const Diagram& p,const Row& u,const Row& v){
 // Groups 4,1 on left; 0,5 on right. Output groups 2,3,6,7.
 V l[2]={v.a,u.b}, r[2]={u.a,v.b}; int o[8]={-1,-1,u.x,u.y,-1,-1,v.x,v.y};
 for(auto [a,b]:p.out){int ca=o[a],cb=o[b]; if(ca>=0&&cb>=0){if(ca!=cb)return 0;}else{int g=ca>=0?b:a,c=ca>=0?ca:cb; int *q=(g==4?&l[0][c]:g==1?&l[1][c]:g==0?&r[0][c]:&r[1][c]);if(--*q<0)return 0;}}
 int lo[3],hi[3];for(int c=0;c<3;c++){if(l[0][c]+l[1][c]!=r[0][c]+r[1][c])return 0;lo[c]=max(0,r[0][c]-l[1][c]);hi[c]=min(l[0][c],r[0][c]);if(lo[c]>hi[c])return 0;}
 long long ans=0;
 for(int i=lo[0];i<=hi[0];i++)for(int j=lo[1];j<=hi[1];j++){int h=p.n[0][0]-i-j;if(h<lo[2]||h>hi[2])continue; V x={i,j,h},y,z,w;for(int c=0;c<3;c++){y[c]=l[0][c]-x[c];z[c]=r[0][c]-x[c];w[c]=l[1][c]-z[c];}ans+=multin[x[0]][x[1]][x[2]]*multin[y[0]][y[1]][y[2]]*multin[z[0]][z[1]][z[2]]*multin[w[0]][w[1]][w[2]];}
 return ans;
}
int main(){fact[0]=1;for(int i=1;i<=12;i++)fact[i]=fact[i-1]*i;for(int i=0;i<=12;i++)for(int j=0;j+i<=12;j++)for(int k=0;k+j+i<=12;k++)multin[i][j][k]=fact[i+j+k]/(fact[i]*fact[j]*fact[k]);
 ifstream f("input.txt");int m,n;f>>m>>n;vector<Row> rows(m);for(auto &r:rows)f>>r.a[0]>>r.a[1]>>r.a[2]>>r.b[0]>>r.b[1]>>r.b[2]>>r.x>>r.y;
 vector<Diagram> ds(n);for(auto &p:ds){int ne;f>>p.d>>p.t>>ne;while(ne--){int a,b;f>>a>>b;int la=a==4?0:a==1?1:-1,lb=b==4?0:b==1?1:-1,ra=a==0?0:a==5?1:-1,rb=b==0?0:b==5?1:-1;if(la>=0&&rb>=0)p.n[la][rb]++;else if(lb>=0&&ra>=0)p.n[lb][ra]++;else p.out.push_back({a,b});}}
 ofstream out("direct_counts.bin",ios::binary);
 for(int i=0;i<m;i++){for(int j=0;j<m;j++){const auto &u=rows[i],&v=rows[j]; // theta: transpose input and then swap the input registers
 Row s={v.b,v.a,u.x,u.y},t={u.b,u.a,v.x,v.y};Z dd=0,tt=0,dp=0,tp=0;
 for(const auto &p:ds){long long a=entry(p,u,v),b=entry(p,s,t);dd+=Z(a)*p.d;tt+=Z(a)*p.t;dp+=Z(b)*p.d;tp+=Z(b)*p.t;}
 Z vals[]={dd,tt,dp,tp};out.write(reinterpret_cast<char*>(vals),sizeof(vals));}if(i%100==0)cerr<<"rows "<<i<<" / "<<m<<endl;}
}
