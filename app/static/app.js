const fileInput=document.getElementById('fileInput');
const browseBtn=document.getElementById('browseBtn');
const dropZone=document.getElementById('dropZone');
const predictBtn=document.getElementById('predictBtn');
const resDiv=document.getElementById('result');
const player=document.getElementById('player');
const progress=document.getElementById('progress');
const bar=document.getElementById('bar');
const about=document.getElementById('about');
document.getElementById('openAbout').addEventListener('click',(e)=>{e.preventDefault();about.showModal()});

let currentFile=null;

browseBtn.addEventListener('click',()=>fileInput.click());
fileInput.addEventListener('change',()=>setAudio(fileInput.files[0]));
dropZone.addEventListener('dragover',(e)=>{e.preventDefault();dropZone.classList.add('drag')});
dropZone.addEventListener('dragleave',()=>dropZone.classList.remove('drag'));
dropZone.addEventListener('drop',(e)=>{e.preventDefault();dropZone.classList.remove('drag');const f=e.dataTransfer.files?.[0];if(f) setAudio(f)});

function setAudio(file){
  currentFile=file;
  player.src=URL.createObjectURL(file);
  predictBtn.disabled=false;
}

predictBtn.addEventListener('click',async()=>{
  if(!currentFile){
    resDiv.innerHTML='<p class="muted">Please add audio first.</p>';
    return;
  }
  const fd=new FormData();
  fd.append('file', currentFile, currentFile.name || 'input.wav');

  predictBtn.disabled=true;
  progress.hidden=false; bar.style.width='10%';
  resDiv.innerHTML='<p class="muted">Uploading & predicting…</p>';

  try{
    const r=await fetch('/api/predict',{method:'POST',body:fd});
    bar.style.width='70%';
    const j=await r.json();
    bar.style.width='100%';
    setTimeout(()=>{progress.hidden=true;bar.style.width='0%'},400);

    if(!j.ok) throw new Error(j.error||'Prediction failed');
    renderResult(j.labels,j.proba,j.label);
  }catch(e){
    resDiv.innerHTML=`<p style="color:#ef4444">Error: ${e.message}</p>`;
  }finally{
    predictBtn.disabled=false;
  }
});

function renderResult(labels,probs,top){
  const rows = labels.map((lab,i)=>{
    const p=probs[i]||0; const pct=(p*100).toFixed(1);
    return `<div class="row"><div class="label">${lab}</div><div class="meter"><span style="width:${pct}%"></span></div><div style="width:60px;text-align:right">${pct}%</div></div>`;
  }).join('');
  resDiv.innerHTML=`<h3>Top emotion: ${top}</h3>${rows}`;
}
