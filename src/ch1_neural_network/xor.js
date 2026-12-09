export const samples = [[0,0,0],[0,1,1],[1,0,1],[1,1,0]];
export const defaultLearningRate = 0.05;
export const sigmoid = z => 1/(1+Math.exp(-z));
export const sigmoidSlope = a => a*(1-a);

export function usesSigmoid(net,layer){
  return net.hiddenSigmoid &&
    (layer<net.layers.length-1 || net.outputSigmoid);
}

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
    values.push(usesSigmoid(net,l)?z.map(sigmoid):z);
  }
  const p=values.at(-1)[0];
  const loss=(p-target)**2/2;
  const errors=Array(net.layers.length);
  for(let l=errors.length-1;l>=0;l--){
    errors[l]=values[l+1].map((a,i)=>{
      const signal=l===errors.length-1?p-target:net.layers[l+1].reduce(
        (sum,row,k)=>sum+row[i]*errors[l+1][k],0);
      return usesSigmoid(net,l)?signal*sigmoidSlope(a):signal;
    });
  }
  // Cap the largest per-weight change for deep networks and manually entered weights.
  let maxGradient=0;
  errors.forEach((layer,l)=>layer.forEach(delta=>{
    for(const input of values[l])maxGradient=Math.max(maxGradient,Math.abs(delta*input));
  }));
  const learningRate=net.learningRate??defaultLearningRate;
  const stepSize=Math.min(learningRate,defaultLearningRate/maxGradient);
  return {p,loss,values,sums,errors,learningRate,stepSize};
}
export function update(net,sample){
  const {values,errors,stepSize}=forward(net,sample);
  net.layers.forEach((layer,l)=>layer.forEach((row,i)=>row.forEach((_,j)=>{
    row[j]-=stepSize*errors[l][i]*values[l][j];
  })));
}

