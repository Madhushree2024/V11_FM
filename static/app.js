const $ = id => document.getElementById(id);
const defaults = {left:38.75,right:78,threshold:221,min_gap:21,prominence:0.25,shadow_strength:1,line_ratio:0.2};
let jobId = null, busy = false;
function values(){return Object.fromEntries(Object.keys(defaults).map(k=>[k,Number($(k).value)]));}
function countSettings(){
  const mode=$('detector-mode').value;
  return {...values(),binary_mode:mode==='binary',rim_tracing:mode==='tracing'};
}
function updateSettings(){const v=values();for(const k in v)$(k+'-value').textContent=k==='shadow_strength'?Math.round(v[k]*100)+'%':k==='line_ratio'?(v[k]===0?'Off · flag only':Math.round(v[k]*10)+' of 10 lines'):k==='prominence'?v[k].toFixed(2):v[k]+(['left','right'].includes(k)?'%':k==='min_gap'?' px':'');for(const id of ['crop','camera-crop']){$(id).style.left=v.left+'%';$(id).style.right=(100-v.right)+'%';}}
for(const k in defaults){
  if(k!=='threshold')$(k).addEventListener('input',updateSettings);
}
$('threshold').oninput=()=>{
  $('detector-mode').value='binary';
  updateSettings();
};
$('reset').onclick=()=>{for(const k in defaults)$(k).value=defaults[k];$('detector-mode').value='adaptive';updateSettings();};
// Ten vertical sample lines across the stack region, on both previews, so you can see where rims are read.
for(const id of ['crop','camera-crop']){const box=$(id);for(let k=0;k<10;k++){const line=document.createElement('i');line.className='vline';line.style.left=((k+.5)*10)+'%';box.appendChild(line);}}
function error(message){$('error').textContent=message;$('error').hidden=false;}
function setBusy(value){busy=value;$('video').disabled=value;$('count').disabled=value||!jobId;$('reset').disabled=value;for(const k in defaults)$(k).disabled=value;for(const id of ['mode-upload','mode-live','detector-mode','live-preview-enabled'])$(id).disabled=value;window.syncCameraControls?.();}
async function refreshStats(){
  try{
    const s=await (await fetch('/api/scan-stats')).json();
    $('scan-stats').textContent='Checked scans: '+s.total+' scan'+(s.total===1?'':'s');
  }catch(e){}
}
const resetTotals=document.createElement('button');
resetTotals.type='button';
resetTotals.id='reset-production';
resetTotals.textContent='Reset shared dashboard';
resetTotals.style.cssText='padding:9px 16px;border:1px solid #b42318;border-radius:6px;background:white;color:#981b14;cursor:pointer';
const resetStatus=document.createElement('span');
resetStatus.setAttribute('role','status');
$('size-editor').appendChild(resetTotals);
$('size-editor').appendChild(resetStatus);
async function resetProduction(){
  if(busy || window.cameraControl?.phase?.()==='scanning'){
    resetStatus.textContent='Finish the scan before resetting totals.';
    return;
  }
  if(!confirm('Zero the shared dashboard only? Scanner totals, plate size and saved scans will stay unchanged.'))return;
  resetTotals.disabled=$('reset-tally').disabled=true;
  resetStatus.textContent='Resetting…';
  try{
    const response=await fetch('/api/dashboard/reset',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});
    if(!response.ok)throw Error();
    const stats=await response.json();
    resetStatus.textContent=stats.total===0?'Shared dashboard reset requested.':'Tally restarted. New scans recorded.';
    await refreshStats();
  }catch(error){
    resetStatus.textContent='Reset not confirmed. Check the dashboard.';
  }finally{
    resetTotals.disabled=$('reset-tally').disabled=false;
  }
}
$('reset-tally').textContent='Reset shared dashboard';
resetTotals.onclick=$('reset-tally').onclick=resetProduction;
let adjustmentResult = null;
let adjustmentTarget = null;

function updatePlateAdjustment() {
  const target = adjustmentTarget;
  const result = adjustmentResult;
  const difference = target !== null && result && !result.provisional
    ? target - result.count : null;
  $('adjustment-number').textContent = difference === null ? '—' : difference > 0 ? '+' + difference : String(difference);
  $('adjustment-action').textContent = result?.needsRecount ? 'Recount required'
    : result?.provisional || !result ? 'Finish the scan'
    : difference === null ? 'Target unavailable'
    : difference === 0 ? 'No change needed'
    : difference > 0 ? 'Add plates' : 'Remove plates';
  $('adjustment-target').textContent = target === null ? '' : 'Target: ' + target + ' plates' + (result?.needsRecount ? ' | Estimate only' : '');
}

function setAdjustmentTarget(size) {
  if (!Number.isInteger(size) || size < 1) return;
  adjustmentTarget = size;
  updatePlateAdjustment();
}

function showResult(result,id,provisional=false){
  // A background preview may not exist yet. Never turn "not ready" into a
  // zero count or dereference a null result.
  if(!result || !Number.isInteger(result.count) || result.count<0)return false;
  $('total').textContent=result.count;$('warnings').replaceChildren();
  const dinoRemoved = result.ridge_details?.dino_final_suppressed || [];
  if (dinoRemoved.length) {
    const note = document.createElement('p');
    note.textContent = 'DINOv2 excluded ' + dinoRemoved.length + ' suspected surface line(s): ' + dinoRemoved.map(item => item.line).join(', ') + ' before renumbering.';
    $('warnings').appendChild(note);
  }
  for(const warning of result.warnings||[]){const p=document.createElement('p');p.textContent=warning;$('warnings').appendChild(p);}
  $('numbered').src=`/files/${id}/numbered.jpg?t=${Date.now()}`;
  window.zoomContext={id,result};
  $('download-image').href=`/files/${id}/numbered.jpg?download=1`;
  const yolo=result.ridge_details?.yolo;
  const masks=$('mask-layer');
  masks.hidden=true;
  masks.onload=null;
  masks.onerror=null;
  $('mask-tools').hidden=true;
  if(!provisional && yolo?.mask_layer){
    masks.onload=()=>{ $('mask-tools').hidden=false; window.setMasks(window.masksVisible); };
    masks.onerror=()=>{ masks.hidden=true; $('mask-tools').hidden=true; };
    masks.src=`/files/${id}/masks.png?t=${Date.now()}`;
  }
  $('instances').hidden=!yolo?.overlay;
  $('instances').href=`/files/${id}/instances.jpg?download=1`;
  $('validation-info').hidden=yolo?.status!=='ok';
  if(yolo?.status==='ok'){
    const unmatched=yolo.review.map(row=>(result.edge_rows||[]).indexOf(row)+1).filter(Boolean);
    const uncertain=result.uncertain_rims||[];
    const summary=['YOLO matched '+yolo.matches.length, 'Suppressed '+yolo.suppressed.length];
    const restored=(yolo.recovered||[]).map(m=>result.edge_rows.indexOf(m.row)+1);
    if(restored.length)summary.push('Recovered rims '+restored.join(', '));
    if(uncertain.length)summary.push('Uncertain rims '+uncertain.join(', '));
    if(unmatched.length)summary.push('Rims without a mask match '+unmatched.join(', '));
    const extra=yolo.instances-yolo.matches.length;
    if(extra>0)summary.push('Unmatched masks '+extra+' (excluded from count)');
    $('validation-info').textContent=summary.join(' | ');
  }
  $('download-phase').hidden=!result.ridge_details?.phase_map;
  $('download-phase').href=`/files/${id}/phase.png?download=1`;
  $('download-json').href=`/files/${id}/result.json?download=1`;
  if(!provisional)refreshStats();$('downloads').hidden=provisional;$('count-kind').textContent=provisional?'live estimate':'plates detected';
  $('count-subtitle').textContent=provisional?'Scan both ends, then finish':'Review the numbered rims below';
  $('result-caption').textContent=provisional?'Provisional count: it can increase or decrease as more of the stack becomes visible.':'Each red line marks one detected plate rim. This is an estimate based on visible edges.';
  const unreliable=result.tracking_status==='unreliable';
  const incomplete=!provisional&&result.tracking_status==='incomplete';
  window.resetLiveDinoReview?.();
  const needsRecount=unreliable||incomplete;
  adjustmentResult = {count: result.count, provisional, needsRecount};
  updatePlateAdjustment();
  $('badge').setAttribute('data-state',needsRecount?'unreliable':'normal');
  $('progress-panel').hidden=true;$('empty').hidden=true;$('result').hidden=false;
  $('badge').textContent=unreliable?'UNRELIABLE SCAN':incomplete?'INCOMPLETE SCAN':provisional?'LIVE ESTIMATE':'COUNT COMPLETE';
  if(needsRecount){$('count-kind').textContent=unreliable?'unreliable estimate':'partial estimate';$('count-subtitle').textContent='Recount required';}
  return true;
}
async function api(url,options){const response=await fetch(url,options);let data;try{data=await response.json();}catch(e){if(e.name==='AbortError')throw e;throw Error('The app returned an unexpected response. Check the terminal and try again.');}if(!response.ok)throw Object.assign(Error(data.error||'The request failed.'),{status:response.status});return data;}
async function upload(file){
  if(!file||busy)return;
  $('error').hidden=true;$('result').hidden=true;$('empty').hidden=true;$('progress-panel').hidden=false;
  $('progress').removeAttribute('value');$('progress-text').textContent='Uploading your file…';$('badge').textContent='UPLOADING';
  jobId=null;setBusy(true);$('file-label').textContent=file.name;
  const isImage=/\.(jpe?g|png|webp|bmp)$/i.test(file.name);
  const form=new FormData();form.append(isImage?'image':'video',file);
  try{
    const data=await api('/api/upload',{method:'POST',body:form});jobId=data.id;
    $('preview').src=data.preview;$('preview-section').hidden=false;
    const info=data.image||data.video;
    $('video-info').textContent=`${info.width} × ${info.height}`+(data.image?' · Image':` · ${info.duration.toFixed(1)} seconds · ${info.fps.toFixed(1)} fps`);
    $('progress-panel').hidden=true;$('empty').hidden=false;$('badge').textContent='READY TO COUNT';setBusy(false);
    if($('automatic').checked)await count();
  }catch(e){error(e.message);$('progress-panel').hidden=true;$('empty').hidden=false;$('badge').textContent='UPLOAD FAILED';setBusy(false);}
}
const delay=ms=>new Promise(resolve=>setTimeout(resolve,ms));
async function count(){
  if(!jobId||busy)return;
  const v=countSettings();if(v.right-v.left<8){error('Choose a stack region at least 8% of the frame width.');return;}
  $('error').hidden=true;setBusy(true);$('result').hidden=true;$('empty').hidden=true;$('progress-panel').hidden=false;
  $('progress').value=0;$('progress-text').textContent='Starting the count…';$('badge').textContent='COUNTING';
  try{
    await api(`/api/jobs/${jobId}/count`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(v)});
    while(true){
      await delay(900);const data=await api(`/api/jobs/${jobId}`);
      $('progress').value=data.progress;$('progress-text').textContent=data.message;
      if(data.status==='error')throw Error(data.message);
      if(data.status==='complete'){
        if(!showResult(data.result,jobId))throw Error('The scan finished without a count. Please try again.');$('count').firstChild.textContent='Count again ';break;
      }
    }
  }catch(e){error(e.message);$('progress-panel').hidden=true;$('empty').hidden=false;$('badge').textContent='NEEDS ATTENTION';}
  finally{setBusy(false);}
}
$('video').onchange=e=>upload(e.target.files[0]);$('count').onclick=count;
for(const event of ['dragenter','dragover'])$('drop').addEventListener(event,e=>{e.preventDefault();if(!busy)$('drop').classList.add('drag');});
for(const event of ['dragleave','drop'])$('drop').addEventListener(event,e=>{e.preventDefault();$('drop').classList.remove('drag');if(event==='drop')upload(e.dataTransfer.files[0]);});
updateSettings();

window.masksVisible=true;
window.setMasks=visible=>{
  window.masksVisible=visible;
  $('mask-layer').hidden=!visible || $('mask-tools').hidden;
  $('toggle-masks').textContent=visible?'Hide YOLO marks':'Show YOLO marks';
  for(const id of ['toggle-masks','zoom-masks'])$(id).setAttribute('aria-pressed',String(visible));
  window.redrawMasks?.();
};
$('toggle-masks').onclick=$('zoom-masks').onclick=()=>window.setMasks(!window.masksVisible);
