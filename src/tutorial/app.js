import {samples, layersFor, forward, update, sigmoid, sigmoidSlope, usesSigmoid, defaultLearningRate} from './xor.js';
const view = document.querySelector('#view');

const id='ch1_neural_network', nonlinearId=id+'-nonlinear';
let rows=structuredClone(samples),preset='XOR',bits=[0,1],target=1;
let hiddenSigmoid=false,outputSigmoid=false,learningRate=defaultLearningRate;
let initial=layersFor([3,3]),net={layers:structuredClone(initial),steps:0,ms:0,history:[]};
// Remove training snapshots written by older versions; theme preferences are independent.
try{
  for(const key of ['tutorial.linear.v1','tutorial.training.v2','tutorial.xor.v1'])localStorage.removeItem(key);
}catch{}
let cursor=0,snapshot=null,timer=null,mode='',rounds=500,completed=0;
let requestedRounds=String(rounds);
const experiments=new Map();

function selectExperiment(nonlinear){
  if(hiddenSigmoid===nonlinear)return;
  stop();
  experiments.set(hiddenSigmoid,{
    rows,preset,bits,target,outputSigmoid,learningRate,initial,net,cursor,snapshot,rounds,completed,requestedRounds,
  });
  hiddenSigmoid=nonlinear;
  const saved=experiments.get(nonlinear);
  if(saved){
    ({rows,preset,bits,target,outputSigmoid,learningRate,initial,net,cursor,snapshot,rounds,completed,requestedRounds}=saved);
    return;
  }
  rows=structuredClone(samples);preset='XOR';bits=[0,1];target=1;
  outputSigmoid=false;learningRate=0.2;rounds=500;requestedRounds=String(rounds);
  // Start with a reproducible, untrained 2 → 3 → 1 XOR example.
  initial=[[[0.6,0.1],[-0.7,-0.8],[-0.8,-0.5]],[[-0.6,-0.45,0]]];
  reset();
}
const sequence=()=>net.layers.flatMap((layer,l)=>layer.map((_,i)=>[l,i]));
const sampleRow=()=>[...bits,target];
function stats(){
  const predictions=rows.map(s=>forward(net,s));
  return {predictions,loss:predictions.reduce((a,r)=>a+r.loss,0)/rows.length,
    correct:predictions.filter((r,i)=>Number(r.p>=0.5)===rows[i].at(-1)).length};
}
function record(){
  const {loss,correct}=stats();
  net.history.push([net.steps,loss,correct/rows.length]);
  if(net.history.length>400)net.history=net.history.filter((_,i)=>i%2===0||i===net.history.length-1);
}
function stop(){clearInterval(timer);timer=null;mode=''}
function clearTrace(){stop();cursor=0;snapshot=null}
function reset(){
  clearTrace();completed=0;net={layers:structuredClone(initial),hiddenSigmoid,outputSigmoid,learningRate,steps:0,ms:0,history:[]};record();
}
function advance(){
  const n=sequence().length;
  if(cursor===2*n)clearTrace();
  if(!cursor){snapshot={...forward(net,sampleRow()),layers:structuredClone(net.layers)}}
  cursor++;
  if(cursor===2*n){
    const start=performance.now();
    if(!net.history.length)record();
    update(net,sampleRow());net.ms+=performance.now()-start;net.steps++;record();
  }
  if(cursor===n||cursor===2*n)stop();
}
function play(direction){
  if(timer){stop();render();return}
  advance();render();
  const n=sequence().length;
  if(cursor===n||cursor===2*n)return;
  mode=direction;timer=setInterval(()=>{advance();render()},460);render();
}
function batch(){
  if(timer){stop();render();return}
  const input=document.querySelector('#rounds');
  if(!input.reportValidity())return;
  rounds=input.valueAsNumber;
  clearTrace();completed=0;mode='batch';
  if(!net.history.length)record();
  timer=setInterval(()=>{
    const start=performance.now(),end=Math.min(completed+Math.max(1,Math.ceil(rounds/45)),rounds);
    while(completed<end){
      for(const row of rows){update(net,row);net.steps++}
      completed++;
    }
    net.ms+=performance.now()-start;record();
    if(completed===rounds)stop();
    render();
  },40);
  render();
}
const theme=document.querySelector('#theme');
function setTheme(value){
  document.documentElement.dataset.theme=value;
  theme.textContent=value==='light'?'深色模式':'浅色模式';
}
setTheme('dark');
try{setTheme(localStorage.getItem('tutorial.theme')||'dark')}catch{}
theme.onclick=()=>{const value=document.documentElement.dataset.theme==='light'?'dark':'light';
  setTheme(value);try{localStorage.setItem('tutorial.theme',value)}catch{}};
let gate='AND', chapters=[];
const fmt = x=>x.toFixed(4);
const table=(headers,rows)=>'<div class="scroll"><table><thead><tr>'+headers.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
const btn=(action,title,cls='')=>`<button data-action="${action}" class="${cls}">${title}</button>`;
function illustration(){
  const canvas=document.querySelector('canvas');
  const c=canvas.getContext('2d');
  canvas.width=600;canvas.height=300;
  for(let j=0;j<34;j++){
    c.beginPath();
    for(let i=0;i<=160;i++){
      const x=i*4, y=65+j*4+Math.sin(i/25+j/15)*42+Math.sin(i/15-j/14)*20;
      if(!i)c.moveTo(x,y);else c.lineTo(x,y);
    }
    c.strokeStyle=`rgba(135,230,194,${0.16+0.55*j/34})`;c.stroke();
  }
}
function courses(){
  view.innerHTML=`<div class="hero"><div><small>FOUNDATION LAB</small><h1>AI 基础实验室</h1><p>从四组输入开始，亲手训练第一个神经网络。</p></div><canvas aria-hidden="true"></canvas></div><h2>课程目录</h2>`+
  chapters.map(ch=>{
    const ready=ch.id===id,tag=ready?'a':'article';
    return `<${tag} class="card" ${ready?'href="#'+id+'"':''}><span class="icon">ƒ</span><div><small>CHAPTER ${String(ch.number).padStart(2,'0')}</small><h3>${ready?'神经网络基础':ch.id.replace(/^ch\d+_?/,'').replaceAll('_',' ')||'第 '+ch.number+' 章'}</h3><p>${ready?'逻辑门、前向计算与反向传播':'课程内容待开放'}</p></div>${ready?'<span class="arrow">进入实验 →</span>':''}</${tag}>`;
  }).join('');
  illustration();
}
const gates={AND:[0,0,0,1],OR:[0,1,1,1],XOR:[0,1,1,0]};
const widths=()=>net.layers.slice(0,-1).map(layer=>layer.length);
const level=l=>l===0?'输入层':l===net.layers.length?'输出层':'隐藏层 '+l;
const options=(max,value)=>Array.from({length:max},(_,i)=>`<option ${i+1===value?'selected':''}>${i+1}</option>`).join('');
function gatePlot(gateName=gate, showBand=false){
  const point=(x,y)=>[64+x*106,170-y*106];
  const line=(x,y,a,b,cls)=>`<line class="${cls}" x1="${x}" y1="${y}" x2="${a}" y2="${b}"/>`;
  const threshold=gateName==='AND'?1.5:0.5;
  const divider=value=>line(...point(value-1.32,1.32),...point(1.32,value-1.32),'boundary');
  const band=[point(-.82,1.32),point(.18,1.32),point(1.32,.18),point(1.32,-.82)];
  const boundary=showBand
    ? `<polygon class="xor-band" points="${band.map(p=>p.join(',')).join(' ')}"/>`+divider(.5)+divider(1.5)
    : gateName==='XOR'?'':divider(threshold);
  return `<figure><svg class="plot" viewBox="0 0 255 220" role="img" aria-label="${gateName} 的四个输入坐标及输出类别">${line(32,170,222,170,'axis')}${line(64,195,64,18,'axis')}<text x="222" y="187">x₁</text><text x="42" y="25">x₂</text><text x="48" y="190">0</text><text x="166" y="190">1</text><text x="43" y="68">1</text>${boundary}${samples.map(([a,b],i)=>{const [x,y]=point(a,b);return `<circle cx="${x}" cy="${y}" r="7" class="class${gates[gateName][i]}"/>`}).join('')}</svg><figcaption><span>○ 输出 0　● 输出 1</span><span class="gate-boundary">${showBand?'两条边界之间输出 1':gateName==='XOR'?'无线性分界':`分界线 x₁ + x₂ = ${threshold}`}</span></figcaption></figure>`;
}

function activeNode(){
  const seq=sequence();
  return cursor?seq[cursor<=seq.length?cursor-1:2*seq.length-cursor]:[];
}
function diagram(){
  const cols=[bits.length,...net.layers.map(l=>l.length)], height=80+Math.max(...cols)*54;
  const activated=cols.map((_,l)=>l>0&&usesSigmoid(net,l-1));
  const columns=[62];
  for(let l=1;l<cols.length;l++)columns.push(columns[l-1]+120+(activated[l-1]?70:0));
  const x=l=>columns[l],outX=l=>x(l)+(activated[l]?70:0),y=(l,i)=>height/2+15+(i-(cols[l]-1)/2)*54;
  const [active,index]=activeNode(), reverse=cursor>sequence().length;
  const edges=[],nodes=[];
  cols.forEach((n,l)=>{
    nodes.push(`<text x="${x(l)}" y="24">${level(l)}</text>`);
    for(let i=0;i<n;i++){
      const lit=l===active+1&&i===index;
      if(l)for(let j=0;j<cols[l-1];j++){
        const coords=`x1="${outX(l-1)}" y1="${y(l-1,j)}" x2="${x(l)}" y2="${y(l,i)}"`;
        const label=`${level(l-1)} #${j+1} → ${level(l)} #${i+1}`;
        edges.push(`<g role="button" tabindex="0" data-edge="${l-1},${i},${j}" aria-label="${label} 初始权重"><title>${label} · 本次计算权重 ${fmt((snapshot?.layers??net.layers)[l-1][i][j])}</title><line class="edge-hit" ${coords}/><line class="wire ${lit?'signal':''} ${reverse?'reverse':''}" ${coords}/></g>`);
      }
      const shown=l===0?bits[i]:snapshot&&(reverse||l<=active||lit||l===active+1&&i<index)?snapshot.values[l][i].toFixed(2):'';
      const summed=activated[l]&&shown!==''?snapshot.sums[l-1][i].toFixed(2):shown;
      if(activated[l]){
        edges.push(`<line class="activation-link ${lit?'signal':''} ${reverse?'reverse':''}" x1="${x(l)+21}" y1="${y(l,i)}" x2="${outX(l)-25}" y2="${y(l,i)}"/>`);
        nodes.push(`<g class="sigmoid-node ${lit?'lit':''}"><title>Sigmoid 激活${shown===''?'':' · 输出 '+shown}</title><rect x="${outX(l)-25}" y="${y(l,i)-16}" width="50" height="32" rx="10"/><text x="${outX(l)}" y="${y(l,i)+5}">${shown===''?'σ':shown}</text></g>`);
      }
      const name=l===0?'x'+(i+1):l===cols.length-1?'p':String(i+1);
      nodes.push(`<g class="${lit?'lit':''}"><title>${level(l)} · ${name}</title><circle cx="${x(l)}" cy="${y(l,i)}" r="21"/><text x="${x(l)}" y="${y(l,i)+5}">${summed===''?name:summed}</text></g>`);
    }
  });
  if(snapshot&&cursor>=sequence().length){
    const last=cols.length-1;
    nodes.push(`<text class="residual" x="${outX(last)}" y="${y(last,0)+41}">误差=${fmt(target-snapshot.p)}</text>`);
  }
  return `<div class="scroll"><svg class="network" style="min-width:${cols.length*88+activated.filter(Boolean).length*55}px" viewBox="0 0 ${outX(cols.length-1)+62} ${height+16}">${edges.join('')}${nodes.join('')}</svg></div>`;
}
function openEdge(edge){
  stop();render();
  const [l,i,j]=edge.split(',').map(Number),dialog=document.querySelector('dialog');
  const original=(snapshot?.layers??net.layers)[l][i][j];
  const count=sequence().length,reverse=cursor>count;
  const phase=reverse?'反向传播':snapshot?'正向传播':'配置网络';
  const factor=reverse?snapshot.values[l][j]:null;
  const signal=reverse?-snapshot.errors[l][i]:null;
  const change=reverse?snapshot.stepSize*signal*factor:null;
  const adjustment=change===null?'—':(change>0?'+':'')+fmt(change);
  dialog.innerHTML=`<h3>${level(l)} #${j+1} → ${level(l+1)} #${i+1}</h3><p>${phase}</p>
    <dl class="edge-values"><dt>本轮原始权重</dt><dd>${fmt(original)}</dd><dt>修正量</dt><dd>${adjustment}</dd><dt>新权重</dt><dd>${change===null?'—':fmt(original+change)}</dd></dl>
    ${reverse?`<p>修正量 = ${rateLabel(snapshot.stepSize)} × (${fmt(signal)}) × (${fmt(factor)})</p>
      <p>${snapshot.stepSize<snapshot.learningRate?`设定 η = ${snapshot.learningRate}，本步防止权重变化过大，实际 η = ${rateLabel(snapshot.stepSize)}。`:''}${cursor===2*count?'本轮更新已应用。':'本轮反向传播结束时应用更新。'}</p>`:''}
    <form><details ${snapshot?'':'open'}><summary>编辑初始权重</summary><label>初始权重（−1 至 1）<input type="number" step="any" required min="-1" max="1" data-ref="${edge}" value="${initial[l][i][j]}"></label><p>保存后从初始权重重新训练。</p><button class="primary">保存初始值</button></details><div class="controls"><button type="button" data-close>关闭</button></div></form>`;
  dialog.showModal();
}
const binary=v=>[0,1].map(n=>`<option ${n===v?'selected':''}>${n}</option>`).join('');
function template(name,count){
  return Array.from({length:2**count},(_,k)=>{
    const xs=Array.from({length:count},(_,j)=>(k>>(count-1-j))&1);
    const sum=xs.reduce((a,b)=>a+b,0);
    return [...xs,name==='XOR'?sum%2:Number(name==='AND'?sum===count:sum>0)];
  });
}
function syncTarget(){target=rows.find(row=>bits.every((v,i)=>row[i]===v))?.at(-1)??0}
function control(action,title,disabled=false){
  return `<button type="button" data-action="${action}" ${disabled?'disabled':''}>${title}</button>`;
}
const rateLabel=value=>Number(value.toPrecision(6));
function linearDerivative(){
  return `<div class="derivative-example">
    <p><strong>以三条边连入输出节点为例</strong></p>
    <p class="mono">P = w<sub>21</sub>x<sub>1</sub> + w<sub>22</sub>x<sub>2</sub> + w<sub>23</sub>x<sub>3</sub></p>
    <p>目标为 y，误差 E = y − P。半平方损失对 P 的导数是 P − y = −E。</p>
    ${table(['权重','输出对权重求导','权重修正量'],[1,2,3].map(i=>[
      `w<sub>2${i}</sub>`,
      `∂P / ∂w<sub>2${i}</sub> = x<sub>${i}</sub>`,
      `Δw<sub>2${i}</sub> = η × E × x<sub>${i}</sub>`,
    ]))}
    <p>新权重 = 原权重 + 修正量。隐藏层用从下一层传回的信号替代 E。</p>
  </div>`;
}
function learningRateField(){
  return `<label>学习率 η <input data-learning-rate type="number" min="0.000001" max="1" step="any" required value="${learningRate}" ${timer?'disabled':''}></label>`;
}
function propagation(){
  const n=sequence().length,back=cursor>=n&&cursor<2*n;
  return `<div class="flow-controls"><div><h3>正向传播</h3><div class="controls">${bits.map((v,i)=>`<label>x<sub>${i+1}</sub> = <select data-bit="${i}">${binary(v)}</select></label>`).join('')}</div>${control('next',cursor===2*n?'再训练一次':'下一步',back||!!timer)} ${control('flow',mode==='flow'?'暂停':'流式展示',back||!!timer&&mode!=='flow')}</div>
  <div><h3>误差反向传播</h3><div class="controls">${learningRateField()}<label>目标输出 = <select id="target">${binary(target)}</select></label></div>${control('back','反向一步',!back||!!timer)} ${control('return',mode==='return'?'暂停':'流式返回',!back||!!timer&&mode!=='return')}</div></div>${hiddenSigmoid?'':linearDerivative()}`;
}
function sampleEditor(){
  const headings=bits.map((_,i)=>'x'+(i+1)).concat('目标输出','');
  const body=rows.map((row,i)=>[
    ...row.map((v,j)=>`<select data-cell="${i},${j}" aria-label="样本 ${i+1} ${headings[j]}">${binary(v)}</select>`),
    `<button data-remove="${i}" aria-label="删除样本 ${i+1}" ${rows.length===1?'disabled':''}>删除</button>`
  ]);
  return `<div class="sample-editor"><h3>训练样本</h3><p>样本和训练记录仅在当前页面暂存，刷新即清空。更改样本后会从初始权重重新训练。</p>${table(headings,body)}${btn('add-row','＋ 添加样本')}</div>`;
}
function samplesChanged(){preset='自定义';syncTarget();reset();render()}
function training(){
  return `<section><h2>训练模型</h2><p>每轮按顺序学习全部样本。每学一个样本，网络做一次正向计算和一次反向更新。</p><div class="controls"><label>数据模板 <select id="preset">${['AND','OR','XOR','自定义'].map(v=>`<option ${v===preset?'selected':''}>${v}</option>`).join('')}</select></label><label>输入数 <select id="inputs">${options(6,bits.length)}</select></label></div>${sampleEditor()}<div class="controls"><label>训练轮数 <input id="rounds" type="number" inputmode="numeric" required min="1" max="10000" step="1" value="${requestedRounds}" ${mode==='batch'?'disabled':''}></label>${learningRateField()}${control('batch',mode==='batch'?'停止训练':'开始训练',!!timer&&mode!=='batch')}${btn('reset-training','重置训练')}</div><progress value="${completed}" max="${rounds}"></progress> ${completed} / ${rounds} 轮${curves()}${results()}</section>`;
}
let exampleTotal=95;
function pricePlot(discount){
  const paid=exampleTotal-(discount&&exampleTotal>=100?20:0);
  const x=value=>42+(value-60)*3.4;
  const y=value=>136-(value-60)*1.65;
  const between=(a,b,c,d)=>`M${x(a)} ${y(b)} L${x(c)} ${y(d)}`;
  const path=discount?between(60,60,100,100)+' '+between(100,80,130,110):between(60,60,130,130);
  return `<figure class="price-example"><figcaption><strong>${discount?'非线性 · 满 100 减 20':'线性 · 原价实付'}</strong><span>${exampleTotal} → ${paid} 元</span></figcaption>
    <svg viewBox="0 0 300 176" role="img" aria-label="${discount?'满减后实付金额':'按原价实付金额'}走势，原价 ${exampleTotal} 元，实付 ${paid} 元">
      <path class="axis" d="M42 20 V136 H282"/>
      <path class="price-guide" d="M${x(100)} 20 V136"/>
      <path class="price-line" d="${path}"/>
      ${discount?`<circle class="price-open" cx="${x(100)}" cy="${y(100)}" r="4"/><circle class="price-point" cx="${x(100)}" cy="${y(80)}" r="3"/>`:''}
      <circle class="price-point" cx="${x(exampleTotal)}" cy="${y(paid)}" r="5"/>
      <text x="42" y="15">实付（元）</text><text x="14" y="${y(100)+4}">100</text><text x="20" y="140">60</text>
      <text x="39" y="152">60</text><text x="${x(100)-11}" y="152">100</text><text x="229" y="170">原价（元）</text>
    </svg></figure>`;
}
function priceExamples(){return pricePlot(false)+pricePlot(true)}
function nonlinearLesson(){
  return `<section><h2>下一步：用非线性模型解决 XOR</h2>
    <label class="example-slider">原价 <input id="example-total" type="range" min="60" max="130" value="${exampleTotal}"> <output id="example-value">${exampleTotal} 元</output></label>
    <div class="example-grid" id="price-examples">${priceExamples()}</div>
    <p class="example-caption">拖过 100 元。左图保持同一斜率，右图的实付在满减处跳变。</p>
    <h3>从一条分界线到两条</h3>
    <div class="example-grid gate-examples">
      <div><h4>OR · 一条直线</h4>${gatePlot('OR')}</div>
      <div><h4>AND · 一条直线</h4>${gatePlot('AND')}</div>
      <div><h4>XOR · 两条直线夹出正类</h4>${gatePlot('XOR',true)}</div>
    </div>
    <div class="xor-combine"><span>OR</span><b>−</b><span>AND</span><b>=</b><strong>XOR</strong></div>
  </section>`;
}
let sigmoidInput=0;
function sigmoidChart(){
  const x=z=>34+(z+6)*26;
  const y=a=>137-a*115;
  const path=fn=>Array.from({length:121},(_,i)=>{
    const z=i/10-6;
    return x(z)+','+y(fn(z));
  }).join(' ');
  const value=sigmoid(sigmoidInput),slope=sigmoidSlope(value);
  const xTicks=Array.from({length:13},(_,i)=>i-6);
  const yTicks=[0,.25,.5,.75,1];
  return `<svg class="sigmoid-chart" viewBox="0 0 368 162" role="img" aria-label="Sigmoid 曲线及其斜率">
    <g class="sigmoid-grid">
      ${xTicks.map(z=>`<line x1="${x(z)}" y1="22" x2="${x(z)}" y2="137"/>`).join('')}
      ${yTicks.map(a=>`<line x1="34" y1="${y(a)}" x2="346" y2="${y(a)}"/>`).join('')}
    </g>
    <path class="axis" fill="none" d="M34 22V137H346"/>
    <line class="sigmoid-guide" x1="${x(sigmoidInput)}" y1="22" x2="${x(sigmoidInput)}" y2="137"/>
    <polyline class="price-line" fill="none" points="${path(sigmoid)}"/>
    <polyline class="slope-line" points="${path(z=>sigmoidSlope(sigmoid(z)))}"/>
    <circle class="price-point" cx="${x(sigmoidInput)}" cy="${y(value)}" r="4"/>
    <circle class="slope-point" cx="${x(sigmoidInput)}" cy="${y(slope)}" r="4"/>
    ${yTicks.map(a=>`<text x="28" y="${y(a)+4}" text-anchor="end">${a}</text>`).join('')}
    ${xTicks.map(z=>`<text x="${x(z)}" y="154" text-anchor="middle">${String(z).replace('-','−')}</text>`).join('')}
    <text x="360" y="154" text-anchor="middle">z</text>
    </svg><p class="sigmoid-values"><span>σ(z) <b>${fmt(value)}</b></span><span>σ′(z) <b>${fmt(slope)}</b></span></p>`;
}
function sigmoidLesson(){
  return `<section id="sigmoid-lesson"><h2>Sigmoid 激活函数</h2>
    <div class="example-grid sigmoid-formulas">
      <figure><math display="block"><semantics><mrow><mi>σ</mi><mo>(</mo><mi>z</mi><mo>)</mo><mo>=</mo><mfrac><mn>1</mn><mrow><mn>1</mn><mo>+</mo><msup><mi>e</mi><mrow><mo>−</mo><mi>z</mi></mrow></msup></mrow></mfrac></mrow><annotation encoding="application/x-tex">\sigma(z)=\frac{1}{1+e^{-z}}</annotation></semantics></math><figcaption>把实数压到 0 和 1 之间</figcaption></figure>
      <figure><math display="block"><semantics><mrow><mi>σ′</mi><mo>(</mo><mi>z</mi><mo>)</mo><mo>=</mo><mi>σ</mi><mo>(</mo><mi>z</mi><mo>)</mo><mo>[</mo><mn>1</mn><mo>−</mo><mi>σ</mi><mo>(</mo><mi>z</mi><mo>)</mo><mo>]</mo></mrow><annotation encoding="application/x-tex">\sigma'(z)=\sigma(z)[1-\sigma(z)]</annotation></semantics></math><figcaption>用节点输出直接计算导数</figcaption></figure>
    </div>
    <label class="example-slider">输入 z <input id="sigmoid-input" type="range" min="-6" max="6" step=".1" value="${sigmoidInput}"> <output id="sigmoid-value">${sigmoidInput}</output></label>
    <div id="sigmoid-chart">${sigmoidChart()}</div>
    <p>实线是函数，虚线是斜率。中间变化快，两端逐渐变平。斜率随输入改变，隐藏节点因此能表达直线做不到的变化。</p>
    <p>二分类输出层可加 sigmoid，把分数映射到 0 和 1 之间。只给输出层加 sigmoid，线性分类边界仍是一条直线。</p>
  </section>`;
}
function networkExperiment(){
  const [layer,node]=activeNode();
  const activated=snapshot&&usesSigmoid(net,layer)&&cursor<=sequence().length;
  const reading=activated?`<p class="activation-reading">加权和 <b>${fmt(snapshot.sums[layer][node])}</b> → sigmoid → 节点输出 <b>${fmt(snapshot.values[layer+1][node])}</b></p>`:'';
  return `<section id="experiment"><h2>配置网络</h2><p>每条线对应一个权重，${hiddenSigmoid?'圆形节点计算加权和，带 σ 的方框是 sigmoid 激活。两者之间直接传值。':'每个节点直接输出输入的加权和。'}点击连线编辑初始权重。</p><div class="controls"><label>隐藏层数 <select id="depth">${options(4,widths().length)}</select></label>${widths().map((w,l)=>`<label>隐藏层 ${l+1} 节点 <select data-width="${l}">${options(8,w)}</select></label>`).join('')}${btn('random','随机初始值')}</div>${hiddenSigmoid?'<label><input id="output-sigmoid" type="checkbox" '+(outputSigmoid?'checked':'')+'> 输出层也使用 sigmoid</label>':''}${diagram()}${reading}${propagation()}</section>${training()}`;
}
function lesson(){
  view.innerHTML=`<a class="back" href="#courses">← 课程目录</a><h1>Ch01-1 线性模型的训练</h1><section><h2>一条直线能分开哪些点？</h2><div class="controls">${Object.keys(gates).map(g=>btn(g,g,g===gate?'selected':'')).join('')}</div><div class="gate-grid">${gatePlot()}${table(['x₁','x₂',gate],samples.map(([x,y],i)=>[x,y,gates[gate][i]]))}</div><p>${{AND:'与门只在两个输入都为 1 时输出 1。用 x₁ + x₂ > 1.5 就能把这个点单独划出来。',OR:'或门只要有一个输入为 1 就输出 1。直线 x₁ + x₂ = 0.5 把原点与另外三点隔开。',XOR:'异或门在两个输入不同时输出 1。正例在正方形的一条对角线上，负例在另一条上，任何一条直线都无法分开它们。多层线性运算仍等价于一次线性运算，因此这个纯线性网络无法把四组 XOR 输入全部分对。'}[gate]}</p></section>
  ${networkExperiment()}
  <section><h2>线性模型卡在 XOR</h2>
    <div class="value">25%</div><p>一次默认 XOR 实验训练 500 轮后，只判对了 4 组中的 1 组。实际准确率见上面的训练结果。</p>
    <p>多层加权求和仍只能画出一条分界线，而 XOR 的正例分布在对角线上。</p>
    <a class="back" href="#${nonlinearId}">继续 Ch01-2 非线性模型 →</a>
  </section>
  <dialog></dialog>`;
}
function nonlinearPage(){
  view.innerHTML=`<a class="back" href="#${id}">← Ch01-1 线性模型的训练</a>
    <h1>Ch01-2 非线性模型</h1>
    ${nonlinearLesson()}${sigmoidLesson()}<p class="example-caption">默认实验用一层隐藏节点、固定初始权重和学习率 0.2。可以比较随机初值或打开输出层 sigmoid 后的收敛速度。</p>${networkExperiment()}<dialog></dialog>`;
}
function results(){
  const s=stats();
  return `<p>已更新 ${net.steps} 次 · 分类正确 ${s.correct}/${rows.length} · 平均损失 ${fmt(s.loss)}</p>`+table(['输入','目标','预测值','判定（≥ 0.5 为 1）'],rows.map((row,i)=>[row.slice(0,-1).join(', '),row.at(-1),fmt(s.predictions[i].p),Number(s.predictions[i].p>=0.5)]));
}
function curves(){
  if(!net.steps)return '';
  const latest=stats();
  function plot(index,title,max,label){
    const points=net.history.filter(row=>Number.isFinite(row[index])).map(row=>[row[0],row[index]]);
    if(points.at(-1)?.[0]!==net.steps)points.push([net.steps,index===1?latest.loss:latest.correct/rows.length]);
    const x=step=>46+276*step/net.steps,y=value=>110-90*value/max;
    const path=points.map(([step,value])=>x(step)+','+y(value)).join(' ');
    const [step,value]=points.at(-1);
    return `<figure><figcaption>${title} <strong>${label(value)}</strong></figcaption><svg viewBox="0 0 350 142" role="img" aria-label="${title}随更新次数变化">
    <path d="M46 20 H322 M46 65 H322 M46 110 H322" fill="none" stroke="var(--border)"/>
    <g fill="currentColor" font-size="11"><text x="40" y="24" text-anchor="end">${label(max)}</text><text x="40" y="113" text-anchor="end">0</text><text x="46" y="132">0</text><text x="184" y="132" text-anchor="middle">更新次数</text><text x="322" y="132" text-anchor="end">${net.steps}</text></g>
    <polyline points="${path}" fill="none" stroke="var(--mint)" stroke-width="2.5"/><circle cx="${x(step)}" cy="${y(value)}" r="3" fill="var(--mint)"/></svg></figure>`;
  }
  const ceiling=Math.max(.01,latest.loss,...net.history.map(row=>row[1]));
  return '<div class="curves">'+plot(1,'训练损失 · 平均半平方误差',ceiling,v=>fmt(v))+plot(2,'训练准确率',1,v=>Number((v*100).toFixed(1))+'%')+'</div>';
}
let monitorTimer,monitorVersion=0;
function metrics(){
  const version=monitorVersion,history=new Map();
  view.innerHTML='<small>SYSTEM MONITOR</small><h1>本机性能看板</h1><p id="sample-time">正在读取硬件数据…</p><div class="hardware"></div>';
  const panel=view.querySelector('.hardware'),status=view.querySelector('#sample-time');
  function card(label,value,reading,detail){
    const section=document.createElement('section');
    section.innerHTML='<h3></h3><div class="value"></div><p></p>';
    section.querySelector('h3').textContent=label;
    section.querySelector('.value').textContent=value;
    section.querySelector('p').textContent=detail;
    if(Number.isFinite(reading)){
      const points=history.get(label)||[];
      points.push(reading);if(points.length>30)points.shift();history.set(label,points);
      const coords=points.map((v,i)=>`${i*10},${34-v*.32}`).join(' ');
      section.insertAdjacentHTML('beforeend',`<svg viewBox="0 0 290 36" aria-label="最近 30 次读数" preserveAspectRatio="none"><polyline points="${coords}" fill="none" stroke="var(--mint)" stroke-width="2"/></svg>`);
    }
    panel.append(section);
  }
  async function refresh(){
    try{
      const response=await fetch('/tutorial/hardware',{cache:'no-store'});
      if(!response.ok)throw Error();
      const data=await response.json();
      if(version!==monitorVersion)return;
      const percent=v=>Number.isFinite(v)?v.toFixed(1)+'%':'暂无读数';
      const gib=bytes=>(bytes/2**30).toFixed(1);
      panel.replaceChildren();
      card('CPU',percent(data.cpu),data.cpu,data.logical_cpus+' 个逻辑处理器');
      const mem=data.memory;
      card('系统内存',percent(mem.percent),mem.percent,`${gib(mem.used)} / ${gib(mem.total)} GiB`);
      data.gpus.forEach((gpu,i)=>{
        card('GPU '+i,percent(gpu.percent),gpu.percent,gpu.name);
        const available=Number.isFinite(gpu.used_mib)&&gpu.total_mib>0;
        const load=available?100*gpu.used_mib/gpu.total_mib:null;
        card('GPU '+i+' 显存',percent(load),load,available?`${(gpu.used_mib/1024).toFixed(1)} / ${(gpu.total_mib/1024).toFixed(1)} GiB`:'显存计数器不可用');
      });
      if(!data.gpus.length)card('GPU','暂无读数',null,'未检测到可通过 nvidia-smi 读取的设备');
      status.textContent='教程服务所在主机 · 最近采样 '+new Date().toLocaleTimeString()+' · 每 2 秒刷新';
    }catch{
      if(version!==monitorVersion)return;
      status.textContent='硬件采样失败，2 秒后重试。';
    }
    if(version===monitorVersion)monitorTimer=setTimeout(refresh,2000);
  }
  refresh();
}
function render(){
  clearTimeout(monitorTimer);monitorVersion++;
  const page=location.hash.slice(1);
  document.querySelectorAll('nav a').forEach((a,i)=>a.classList.toggle('active',i===Number(page==='metrics')));
  if(page===id||page===nonlinearId){
    selectExperiment(page===nonlinearId);
    if(hiddenSigmoid)nonlinearPage();else lesson();
  }else if(page==='metrics')metrics();else courses();
}
view.addEventListener('keydown',e=>{
  if(e.target.dataset.edge&&['Enter',' '].includes(e.key)){e.preventDefault();openEdge(e.target.dataset.edge)}
});
view.addEventListener('click',e=>{
  if(e.target.hasAttribute('data-remove')&&rows.length>1){rows.splice(Number(e.target.dataset.remove),1);samplesChanged();return}
  const edge=e.target.closest('[data-edge]');if(edge){openEdge(edge.dataset.edge);return}
  if(e.target.matches('[data-close]')){document.querySelector('dialog').close();return}
  const a=e.target.closest('button')?.dataset.action;if(!a)return;
  if(a==='add-row'){rows.push(Array(bits.length+1).fill(0));samplesChanged();return}
  if(a in gates)gate=a;
  if(a==='reset-training'){
    if(!window.confirm('恢复当前设定的初始权重并清空训练进度？样本和网络结构会保留。'))return;
    reset();
  }
  if(a==='random'){initial=layersFor(widths(),bits.length);reset()}
  if(a==='next'||a==='back')advance();
  if(a==='flow'||a==='return'){play(a);return}
  if(a==='batch'){batch();return}
  render();
});
view.addEventListener('submit',e=>{
  e.preventDefault();
  for(const input of e.target.querySelectorAll('[data-ref]')){
    const [l,i,j]=input.dataset.ref.split(',').map(Number);initial[l][i][j]=input.valueAsNumber;
  }
  e.target.closest('dialog').close();
  reset();render();
});

view.addEventListener('input',e=>{
  if(e.target.id==='sigmoid-input'){
    sigmoidInput=e.target.valueAsNumber;
    view.querySelector('#sigmoid-value').value=sigmoidInput;
    view.querySelector('#sigmoid-chart').innerHTML=sigmoidChart();
  }
  if(e.target.id==='rounds')requestedRounds=e.target.value;
  if(e.target.id==='example-total'){
    exampleTotal=e.target.valueAsNumber;
    view.querySelector('#example-value').value=exampleTotal+' 元';
    view.querySelector('#price-examples').innerHTML=priceExamples();
  }
});

view.addEventListener('change',e=>{
  const el=e.target;
  if(el.hasAttribute('data-learning-rate')){
    if(!el.reportValidity()){el.value=learningRate;return}
    learningRate=el.valueAsNumber;
    net.learningRate=learningRate;
    for(const input of view.querySelectorAll('[data-learning-rate]'))input.value=learningRate;
    if(snapshot&&cursor<2*sequence().length)Object.assign(snapshot,forward(net,sampleRow()));
    return;
  }
  if(el.id==='output-sigmoid'){outputSigmoid=el.checked;reset();render();return}
  if(el.hasAttribute('data-cell')){
    const [i,j]=el.dataset.cell.split(',').map(Number);
    rows[i][j]=Number(el.value);samplesChanged();
    view.querySelector(`[data-cell="${i},${j}"]`).focus({preventScroll:true});return;
  }
  if(el.hasAttribute('data-bit')){bits[Number(el.dataset.bit)]=Number(el.value);syncTarget();clearTrace()}
  else if(el.id==='target'){target=Number(el.value);clearTrace()}
  else if(el.id==='depth'||el.hasAttribute('data-width')){
    const sizes=widths();
    if(el.id==='depth'){while(sizes.length<Number(el.value))sizes.push(3);sizes.length=Number(el.value)}
    else sizes[Number(el.dataset.width)]=Number(el.value);
    initial=layersFor(sizes,bits.length);reset()
  }else if(el.id==='preset'||el.id==='inputs'){
    if(el.id==='inputs'){
      bits=Array(Number(el.value)).fill(0);initial=layersFor(widths(),bits.length);
      rows=template(preset==='自定义'?'XOR':preset,bits.length);
    }else{preset=el.value;if(preset!=='自定义')rows=template(preset,bits.length)}
    syncTarget();reset();
  }else return;
  render();
});
window.addEventListener('hashchange',()=>{stop();render();window.scrollTo(0,0)});
try{const res=await fetch('/tutorial/chapters');if(!res.ok)throw Error();chapters=await res.json();render()}catch{view.textContent='章节读取失败，请刷新重试。'}

