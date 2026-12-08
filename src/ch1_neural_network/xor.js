export const samples = [[0,0,0],[0,1,1],[1,0,1],[1,1,0]];
const rate = 0.05;

// Each row contains incoming weights.
export function layersFor(widths, inputs=2) {
  return [...widths,1].map((width,l)=>Array.from({length:width},()=>
    Array.from({length:widths[l-1] ?? inputs},()=>(Math.random()*2-1)*Math.min(1,Math.sqrt(3/(widths[l-1] ?? inputs))))));
}
export function forward(net,sample) {
  const target=sample.at(-1), values=[sample.slice(0,-1)], sums=[];
  for(const [l,layer] of net.layers.entries()){
    const z=layer.map(row=>values[l].reduce((s,v,i)=>s+v*row[i],0));
    sums.push(z);
    values.push(z);
  }
  const p=values.at(-1)[0];
  const loss=(p-target)**2/2;
  const errors=Array(net.layers.length);
  errors[errors.length-1]=[p-target];
  for(let l=errors.length-2;l>=0;l--){
    errors[l]=values[l+1].map((_,i)=>net.layers[l+1].reduce(
      (s,row,k)=>s+row[i]*errors[l+1][k],0));
  }
  // Cap the largest per-weight change for deep networks and manually entered weights.
  let maxGradient=0;
  errors.forEach((layer,l)=>layer.forEach(delta=>{
    for(const input of values[l])maxGradient=Math.max(maxGradient,Math.abs(delta*input));
  }));
  const stepSize=rate/Math.max(1,maxGradient);
  return {p,loss,values,sums,errors,stepSize};
}
export function update(net,sample){
  const {values,errors,stepSize}=forward(net,sample);
  net.layers.forEach((layer,l)=>layer.forEach((row,i)=>row.forEach((_,j)=>{
    row[j]-=stepSize*errors[l][i]*values[l][j];
  })));
}

