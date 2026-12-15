// Live velocity evaluation for the two fixed DeepONet checkpoints.
const W = 5, RE = 30, NX = 91, NY = 27;
const knots = [...Array(6).fill(0), ...Array.from({length:79}, (_,i)=>(i+1)/16), ...Array(6).fill(W)];
let packed, inletWeights, wallEngine, inletBasis;
const binary = text => Uint8Array.from(atob(text), c=>c.charCodeAt(0));
const lerp = (a,b,t) => a+(b-a)*t;

function dense(x, [offset,n,m], activate){
  const out=Float64Array.from(inletWeights.subarray(offset+n*m,offset+n*m+m));
  for(let i=0,k=offset;i<n;i++)for(let j=0;j<m;j++)out[j]+=x[i]*inletWeights[k++];
  if(activate)for(let j=0;j<m;j++)out[j]=Math.tanh(out[j]);
  return out;
}
function gated(x,nets){
  const a=dense(x,nets[5],true),b=dense(x,nets[6],true);
  let h=x;
  for(let i=0;i<4;i++){
    h=dense(h,nets[i],true);
    for(let j=0;j<h.length;j++)h[j]=b[j]+h[j]*(a[j]-b[j]);
  }
  return dense(h,nets[4],false);
}
function spline(values){
  const n=values.length-1,delta=values.slice(1).map((v,i)=>v-values[i]);
  const m=values.map((_,i)=>i===0?delta[0]:i===n?delta[n-1]:delta[i-1]*delta[i]<=0?0:2*delta[i-1]*delta[i]/(delta[i-1]+delta[i]));
  const coeff=[],prefix=[0];
  for(let i=0;i<n;i++){
    const row=[m[i]+m[i+1]-2*delta[i],3*delta[i]-2*m[i]-m[i+1],m[i],values[i]];
    const [a,b,c,d]=row;
    coeff.push(row);prefix.push(prefix[i]+(a/4+b/3+c/2+d)/n);
  }
  const flux=prefix[n];
  if(flux<.025)throw new Error("پروفایل سرعت باید دبی مثبت داشته باشد.");
  for(const row of coeff)for(let j=0;j<4;j++)row[j]/=flux;
  const profile={coeff,prefix:prefix.map(v=>v/flux),values:values.map(v=>v/flux)};
  let energy=0,deriv=0;
  for(let i=0;i<n;i++)for(let j=0;j<4;j++){
    const t=(j+.5)/4,y=(i+t)/n,[a,b,c,d]=coeff[i];
    energy+=(((a*t+b)*t+c)*t+d-6*y*(1-y))**2;
    deriv+=(n*((3*a*t+2*b)*t+c)-6+12*y)**2;
  }
  profile.mode=energy<1e-8?1:Math.max(1,Math.min(128,Math.sqrt(deriv/energy)/Math.PI));
  return profile;
}
function integrateProfile(profile,y){
  const n=profile.coeff.length,j=Math.max(0,Math.min(n-1,Math.floor(y*n))),t=y*n-j;
  const [a,b,c,d]=profile.coeff[j];
  return profile.prefix[j]+(((a*t/4+b/3)*t+c/2)*t+d)*t/n;
}
function trunk(x,y){
  const features=[2*x/W-1,2*y-1];
  for(const fn of [Math.sin,Math.cos])for(let i=1;i<=48;i++)features.push(fn(Math.PI*y*i)/i);
  for(const scale of [.02,.05,.1,.3,1,3])features.push(Math.exp(-x/scale));
  features.push(Math.log1p(20*x)/Math.log(101),x/W);
  return gated(features,packed.inlet.layers[3]);
}
const derivativeStep=1e-5;
const queries=(x,y)=>[[x,y+derivativeStep],[x,y-derivativeStep],[x-derivativeStep,y],[x+derivativeStep,y]];
function inletPotential(x,y,trunkValue,context){
  const {profile,branch,alpha,beta}=context;
  let raw=0;for(let i=0;i<branch.length;i++)raw+=branch[i]*trunkValue[i];
  const base=y*y*(3-2*y), decay=Math.exp(-alpha*x)*(1-alpha*Math.expm1(-beta*x)/beta);
  return base+(integrateProfile(profile,y)-base)*decay+
    16*y*y*(1-y)**2*Math.expm1(-x/.1)**2*raw/8;
}
function inletContext(values){
  const profile=spline(values);
  const input=profile.values.map((u,i)=>u-6*(i/256)*(1-i/256));
  input.push(Math.log10(RE/10),Math.log1p(profile.mode)/5);
  const branch=gated(input,packed.inlet.layers[0]);
  const k=Math.PI*profile.mode,alpha=2*k*k/(Math.sqrt(RE*RE+4*k*k)+RE), beta=RE*alpha/(k+alpha);
  return {profile,branch,alpha,beta};
}
function inletVelocity(x,y,context,basis){
  if(y===0||y===1)return [0,0];
  if(x===0){
    const i=Math.min(255,Math.floor(y*256)),t=y*256-i,[a,b,c,d]=context.profile.coeff[i];
    return [((a*t+b)*t+c)*t+d,0];
  }
  const points=queries(x,y);
  const [a,b,c,d]=points.map(([xx,yy],i)=>inletPotential(xx,yy,basis?.[i]??trunk(xx,yy),context));
  return [(a-b)/(2*derivativeStep),(c-d)/(2*derivativeStep)];
}
function inletField(values){
  const context=inletContext(values),field=new Float32Array(NX*NY*2),walls=new Float32Array(NX*2);
  if(!inletBasis)inletBasis=Array(NX*NY);
  for(let i=0;i<NX;i++){walls[2*i]=0;walls[2*i+1]=1;}
  for(let j=0;j<NY;j++)for(let i=0;i<NX;i++){
    const index=j*NX+i,x=W*i/(NX-1),y=j/(NY-1);
    if(i>0&&j>0&&j<NY-1&&!inletBasis[index])inletBasis[index]=queries(x,y).map(([xx,yy])=>trunk(xx,yy));
    field.set(inletVelocity(x,y,context,inletBasis[index]),2*index);
  }
  return {field,walls,nx:NX,ny:NY,profile:context.profile.values};
}

function deBoor(spline,x){
  const {coeff,k,p}=spline;
  if(x<=0)return coeff[0];
  if(x>=W)return coeff.at(-1);
  const i=Math.min(coeff.length-1,Math.floor(x*16)+p);
  const work=coeff.slice(i-p,i+1);
  for(let r=1;r<=p;r++)for(let j=p;j>=r;j--){
    const n=i-p+j;
    work[j]=lerp(work[j-1],work[j],(x-k[n])/(k[n+p-r+1]-k[n]));
  }
  return work[p];
}
function derive({coeff,k,p}){
  return {coeff:coeff.slice(0,-1).map((v,i)=>p*(coeff[i+1]-v)/(k[i+p+1]-k[i+1])),k:k.slice(1,-1),p:p-1};
}
function wallCurves(geometry){
  return geometry.map(coeff=>{const s={coeff,k:knots,p:5},a=derive(s);return [s,a,derive(a)];});
}
function local(curves,x,d=0){
  const [bottom,top]=curves.map(wall=>deBoor(wall[d],x));
  return [(bottom+top)/2,top-bottom];
}
async function initializeWall(){
  const {instance}=await WebAssembly.instantiate(binary(packed.wall.engine),{env:{sketch_tanh:Math.tanh,sketch_exp:Math.exp}});
  const api=instance.exports,view=(offset,length)=>new Float32Array(api.memory.buffer,offset,length);
  const weights=new Float32Array(binary(packed.wall.weights).buffer);
  view(api.weight_buffer(),weights.length).set(weights);
  return {api,sensors:view(api.sensor_buffer(),514),queries:view(api.field_buffer(),192*8),output:view(api.result_buffer(),192*3)};
}
async function wallField(geometry){
  wallEngine??=await initializeWall();
  const {api,sensors,queries:buffer,output}=wallEngine,curves=wallCurves(geometry);
  for(let i=0;i<257;i++){
    const [c,g]=local(curves,W*i/256);
    sensors[i]=c;sensors[257+i]=g;
  }
  api.prepare(Math.log10(RE/10));
  const grid=Array.from({length:NX},(_,i)=>{
    const x=W*i/(NX-1);
    return [x,0,...local(curves,x),...local(curves,x,1),...local(curves,x,2)];
  });
  const field=new Float32Array(NX*NY*2),walls=new Float32Array(NX*2);
  grid.forEach(([, ,c,g],i)=>{walls[2*i]=c-g/2;walls[2*i+1]=1+c+g/2;});
  for(let start=0;start<NX*NY;start+=192){
    const count=Math.min(192,NX*NY-start);
    for(let j=0;j<count;j++){
      const index=start+j;
      buffer.set(grid[index%NX],8*j);buffer[8*j+1]=Math.floor(index/NX)/(NY-1);
    }
    api.evaluate(count,RE);
    for(let j=0;j<count;j++){field[2*(start+j)]=output[3*j];field[2*(start+j)+1]=output[3*j+1];}
  }
  return {field,walls,nx:NX,ny:NY};
}
self.onmessage=async({data})=>{
  if(data.kind==="init"){
    packed=data.packed;
    inletWeights=new Float32Array(binary(packed.inlet.weights).buffer);
    return;
  }
  try{
    const result=data.phase===2?inletField(data.input):await wallField(data.input);
    if(!result.field.every(Number.isFinite))throw new Error("میدان متناهی به دست نیامد.");
    self.postMessage({id:data.id,...result},[result.field.buffer,result.walls.buffer]);
  }catch(error){self.postMessage({id:data.id,error:error.message});}
};
