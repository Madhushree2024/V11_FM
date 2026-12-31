(() => {
  let mode = 'upload', phase = 'off', stream = null, scanId = null;
  let cameraOpening = null;
  let reconnectTimer=null, reconnectGeneration=0;
  function stopReconnect(){
    clearTimeout(reconnectTimer);
    reconnectTimer=null;
    reconnectGeneration++;
  }
  // Windows can announce the returning USB device before cancellation finishes.
  // Only reopen the selected preview. Never resume a scan or issue GO here.
  function recoverPreview(){
    stopReconnect();
    const generation=reconnectGeneration;
    const delays=[1200,2000,4000,8000];
    const schedule=()=>{
      if(generation!==reconnectGeneration||mode!=='live'||stream||!delays.length)return;
      reconnectTimer=setTimeout(async()=>{
        reconnectTimer=null;
        if(generation!==reconnectGeneration||mode!=='live'||stream)return;
        if(!busy&&phase==='off'&&!cameraOpening){
          await enableCamera(true);
          if(generation!==reconnectGeneration)return;
          if(phase==='preview'){
            $('camera-status').textContent='CAMERA RECONNECTED · PREVIEW ONLY';
            return;
          }
        }
        schedule();
      },delays.shift());
    };
    schedule();
  }
  let timer = null, inFlight = null, encoding = null, started = 0, maxSeconds = 120, lastEstimate = -1, targetFps = 30;
  let videoCallback = null, watchdog = null, lastObservedAt = 0, nextSampleAt = -Infinity;
  let captureStats, lastVideoFrame, sampleId, cameraFps, firstFrameResult, resolveFirstFrame;
  let frameTimings;
  let captureFailure = null, frameLimitReached = false;
  const pendingFrames = [];
  // Buffer about 267 ms at 30 fps while the server recovers a difficult shift.
  const maxPendingFrames = 8;
  const canvas = document.createElement('canvas');
  let captureLimit = 960;
  const view = $('camera-video');
  const clock = seconds => `${String(Math.floor(seconds/60)).padStart(2,'0')}:${String(Math.floor(seconds%60)).padStart(2,'0')}`;
  const mediaError = e => ({NotAllowedError:'Camera permission was denied. Allow camera access for this page, then try again.',
    NotFoundError:'No camera was found. Connect a USB camera or enable your built-in camera.',
    NotReadableError:'The camera is in use or unavailable. Close other camera apps and try again.',
    OverconstrainedError:'That camera is unavailable. Choose another camera.'}[e.name] || e.message || 'The camera could not start.');

  async function cameraApi(url, options={}, timeoutMs=15000) {
    const controller = new AbortController();
    const timeout = setTimeout(()=>controller.abort(),timeoutMs);
    try { return await api(url,{...options,signal:controller.signal}); }
    catch(e) { if(e.name==='AbortError')throw Error('The camera scan stopped responding. Start a new scan.');throw e; }
    finally { clearTimeout(timeout); }
  }
  function stopTracks() {
    if(stream)for(const track of stream.getTracks()){track.onended=null;track.stop();}
    stream=null;view.srcObject=null;$('camera-view').hidden=true;
  }
  function stopCapture() {
    clearTimeout(timer);
    clearTimeout(watchdog);
    if(videoCallback!==null)view.cancelVideoFrameCallback(videoCallback);
    videoCallback=null;
    resolveFirstFrame?.(false);
    resolveFirstFrame=null;
  }
  window.syncCameraControls = () => {
    $('camera-enable').disabled=busy;
    $('camera-device').disabled=busy;
    $('camera-enable').textContent=stream?'Close camera':'Enable camera';
    $('camera-start').hidden=['starting','scanning','finishing','cancelling'].includes(phase);
    $('camera-start').disabled=busy||phase!=='preview';
    $('camera-finish').hidden=phase!=='scanning';
    $('camera-cancel').hidden=phase!=='scanning';
  };
  function selectMode(next) {
    if(busy)return;
    stopReconnect();stopTracks();phase='off';mode=next;jobId=null;
    $('upload-panel').hidden=next!=='upload';$('camera-panel').hidden=next!=='live';$('count').hidden=next!=='upload';
    $('mode-upload').setAttribute('aria-pressed',String(next==='upload'));
    $('mode-live').setAttribute('aria-pressed',String(next==='live'));
    $('result').hidden=true;$('progress-panel').hidden=true;$('empty').hidden=false;$('error').hidden=true;
    $('badge').textContent='READY WHEN YOU ARE';$('badge').setAttribute('data-state','normal');setBusy(false);
  }
  // The camera is chosen automatically: an external/USB camera when there is
  // one, otherwise the first camera. Labels are hidden until camera permission
  // has been granted, so a first probe may be needed.
  const BUILT_IN=/integrated|built-?in|internal|facetime|isight|truevision|easycamera|front|infrared|\bir\b|virtual|obs|droidcam/i;
  async function videoInputs(){return (await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==='videoinput');}
  const picker=$('camera-device');
  const cameraKey='V11_FM.camera';
  let saved=null;
  try { saved=JSON.parse(localStorage.getItem(cameraKey)||'null'); } catch {}
  function showDevices(devices, selected){
    picker.replaceChildren();
    const option=(value,label)=>{
      const item=document.createElement('option');
      item.value=value;item.textContent=label;picker.appendChild(item);
    };
    if(!selected)option('',saved?'Saved camera unavailable — choose a camera':'Choose a camera');
    devices.forEach((d,i)=>option(d.deviceId,i+' — '+(d.label||'Camera')));
    picker.value=selected||'';
  }
  async function pickCamera(requested){
    let devices=await videoInputs();
    if(devices.some(d=>!d.label)){
      const probe=await navigator.mediaDevices.getUserMedia({audio:false,video:true});
      probe.getTracks().forEach(t=>t.stop());
      devices=await videoInputs();
    }
    const external=devices.filter(d=>!BUILT_IN.test(d.label));
    const sameName=devices.filter(d=>saved?.label && d.label===saved.label);
    const choice=requested?devices.find(d=>d.deviceId===requested):
      saved?(devices.find(d=>d.deviceId===saved.id)||
        (sameName.length===1 && saved.unique?sameName[0]:null)):
      external.find(d=>/^USB Camera( |$)/i.test(d.label))||external.find(d=>/usb/i.test(d.label))||external[0]||devices[0];
    showDevices(devices,choice?.deviceId);
    if(!choice?.deviceId)throw Error('Camera unavailable. Reconnect it or choose a camera from the list.');
    return {id:choice.deviceId,label:choice.label,unique:devices.filter(d=>d.label===choice.label).length===1};
  }
  picker.onchange=async()=>{
    if(busy||!picker.value)return;
    const requested=picker.value;
    stopTracks();phase='off';
    await enableCamera(false,requested);
  };
  navigator.mediaDevices?.addEventListener?.('devicechange',async()=>{
    if(!stream||busy)return;
    try {
      const devices=await videoInputs();
      if(stream&&!busy)showDevices(devices,stream.getVideoTracks()[0].getSettings().deviceId);
    } catch {}
  });
  const cameraAlive=()=>stream?.getVideoTracks()[0]?.readyState==='live';
  function enableCamera(quiet=false,requested=null) {
    if(!quiet)stopReconnect();
    if(cameraOpening)return cameraOpening;
    if(busy)return;
    if(stream){stopTracks();phase='off';setBusy(false);return;}
    if(!navigator.mediaDevices?.getUserMedia){error('Camera access is unavailable. Open this app at http://127.0.0.1:8765 in Chrome, Edge or Safari.');return;}
    cameraOpening=openCamera(quiet,requested).finally(()=>{cameraOpening=null;});
    return cameraOpening;
  }
  async function openCamera(quiet,requested) {
    $('error').hidden=true;phase='opening';setBusy(true);
    try {
      const choice=await pickCamera(requested);
      const device=choice.id;
      stream=await navigator.mediaDevices.getUserMedia({audio:false,video:{
        ...(device?{deviceId:{exact:device}}:{}),width:{ideal:captureLimit},height:{ideal:540},aspectRatio:{ideal:16/9},frameRate:{ideal:30},resizeMode:{ideal:"none"}}});
      view.srcObject=stream;await view.play();
      if(!view.videoWidth||!view.videoHeight)throw Error('The camera did not provide a readable view.');
      $('camera-view').hidden=false;$('camera-status').textContent='PREVIEW · NOT SCANNING';$('camera-clock').textContent='00:00';
      const track=stream.getVideoTracks()[0];
      if(track.getSettings().deviceId && track.getSettings().deviceId!==choice.id)throw Error('Camera changed. Select the scanner camera again.');
      saved=choice;
      try { localStorage.setItem(cameraKey,JSON.stringify(saved)); } catch {}
      const {frameRate:reportedFps,width,height}=track.getSettings();
      $('camera-help').textContent=`${width||view.videoWidth} x ${height||view.videoHeight} · ${reportedFps?`Camera reports ${Math.round(reportedFps)} fps. `:''}Capture targets 30 fps; received FPS is shown during scanning. No microphone is used.`;
      track.onended=async()=>{
        if(stream?.getVideoTracks()[0]!==track)return;
        if(phase==='scanning'){
          await cancelScan('Camera disconnected. The scan was cancelled. Check the USB cable and port.',false);
        } else {
          stopTracks();
          if(!['starting','finishing','cancelling'].includes(phase)){phase='off';setBusy(false);}
          error('Camera disconnected. Checking for the selected camera.');
        }
        recoverPreview();
      };
      phase='preview';
    } catch(e) {stopTracks();phase='off';if(!quiet||saved)error(mediaError(e));}
    finally {setBusy(false);}
  }
  async function startScan(isCurrent=()=>true) {
    if(typeof isCurrent!=='function')isCurrent=()=>true;
    if(busy||phase!=='preview'||!isCurrent())return false;
    const settings={...countSettings(),preview_enabled:$('live-preview-enabled').checked};
    if(settings.right-settings.left<8){error('Choose a stack region at least 8% of the frame width.');return false;}
    $('error').hidden=true;phase='starting';setBusy(true);
    const cameraStream=stream;
    try {
      const data=await cameraApi('/api/live/start',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(settings)});
      if(!isCurrent()||stream!==cameraStream){
        void cameraApi(`/api/live/${data.id}/cancel`,{method:'POST'}).catch(()=>{});
        phase=stream?'preview':'off';setBusy(false);return false;
      }
      scanId=data.id;jobId=data.id;maxSeconds=data.max_seconds;targetFps=data.target_fps||30;started=performance.now();lastEstimate=-1;
      const useVideoFrames=typeof view.requestVideoFrameCallback==='function'&&typeof view.cancelVideoFrameCallback==='function';
      captureStats={method:useVideoFrames?'video_frame_callback':'timer',requests:0,slow_requests:0,
        max_request_ms:0,skipped_while_busy:0};
      frameTimings={jpeg_encoding_ms:[],upload_queue_ms:[],request_round_trip_ms:[]};
      if(useVideoFrames)Object.assign(captureStats,{missed_presented_frames:0,repeated_frames:0,
        skipped_for_rate_limit:0,long_source_gaps:0,max_source_gap_ms:0});
      cameraFps=stream.getVideoTracks()[0].getSettings().frameRate||targetFps;
      lastVideoFrame=null;nextSampleAt=-Infinity;lastObservedAt=started;sampleId=0;
      captureFailure=null;frameLimitReached=false;
      firstFrameResult=new Promise(resolve=>{resolveFirstFrame=resolve;});
      phase='scanning';$('result').hidden=true;$('empty').hidden=true;$('progress-panel').hidden=false;
      $('progress').removeAttribute('value');$('progress-text').textContent='Receiving camera frames…';$('badge').textContent='LIVE SCAN';
      $('camera-status').textContent='SCANNING · SHOW BOTH ENDS';syncCameraControls();
      if(useVideoFrames)videoCallback=view.requestVideoFrameCallback(observeVideoFrame);
      else void captureTick();
      watchCapture();
      return true;
    } catch(e){phase=stream?'preview':'off';error(e.message);setBusy(false);return false;}
  }
  function watchCapture() {
    if(phase!=='scanning')return;
    const now=performance.now();
    const remaining=maxSeconds*1000-(now-started);
    if(remaining<=0){void finishScan();return;}
    if(captureStats.method==='video_frame_callback'&&now-lastObservedAt>=5000){
      void cancelScan('The camera stopped delivering new frames. Start a new scan.');return;
    }
    watchdog=setTimeout(watchCapture,Math.min(1000,remaining));
  }
  function observeVideoFrame(now, metadata) {
    videoCallback=null;
    if(phase!=='scanning')return;
    videoCallback=view.requestVideoFrameCallback(observeVideoFrame);
    const presentationMs=metadata.presentationTime;
    const hasCapture=Number.isFinite(metadata.captureTime)&&metadata.captureTime>=0;
    const hasMedia=Number.isFinite(metadata.mediaTime)&&metadata.mediaTime>0;
    const frame={id:metadata.presentedFrames,presentation_ms:presentationMs,
      clock:hasCapture?'camera_capture':hasMedia?'media_time':'presentation',
      timestamp_ms:hasCapture?metadata.captureTime:hasMedia?metadata.mediaTime*1000:presentationMs};
    const previous=lastVideoFrame;
    if(previous){
      const step=frame.id-previous.id;
      if(step>1)captureStats.missed_presented_frames+=step-1;
      if(step<=0||(frame.clock===previous.clock&&frame.clock!=='presentation'&&frame.timestamp_ms===previous.timestamp_ms)){
        captureStats.repeated_frames++;
        if(step>0)lastVideoFrame=frame;
        return;
      }
      const elapsed=frame.clock===previous.clock?frame.timestamp_ms-previous.timestamp_ms:presentationMs-previous.presentation_ms;
      captureStats.max_source_gap_ms=Math.max(captureStats.max_source_gap_ms,elapsed);
      if(elapsed>(step+.75)*1000/cameraFps)captureStats.long_source_gaps++;
    }
    lastVideoFrame=frame;
    lastObservedAt=now;
    // A rate limiter on a nominal 30 fps camera skips valid frames whenever
    // callback spacing jitters around 33 ms. Throttle only faster cameras.
    if(cameraFps>targetFps+1){
      if(presentationMs+2<nextSampleAt){captureStats.skipped_for_rate_limit++;return;}
      const interval=1000/targetFps;
      nextSampleAt=Math.max(presentationMs,nextSampleAt)+interval;
    }
    captureFrame(frame);
  }
  function captureTick() {
    if(phase!=='scanning')return;
    const began=performance.now();
    captureFrame({id:++sampleId,clock:'browser_sample',timestamp_ms:began,presentation_ms:began});
    timer=setTimeout(captureTick,Math.max(0,1000/targetFps-(performance.now()-began)));
  }
  function captureFrame(frame) {
    if(encoding){captureStats.skipped_while_busy++;return;}
    const id=scanId;
    const task=(async()=>{
      const encodeStarted=performance.now();
      if(!stream||!view.videoWidth)throw Error('The camera stopped providing frames.');
      const width=Math.min(captureLimit,view.videoWidth),height=Math.round(view.videoHeight*width/view.videoWidth);
      if(canvas.width!==width||canvas.height!==height){canvas.width=width;canvas.height=height;}
      canvas.getContext('2d').drawImage(view,0,0,canvas.width,canvas.height);
      const blob=await new Promise(resolve=>{
        const timeout=setTimeout(()=>resolve(null),5000);
        canvas.toBlob(image=>{clearTimeout(timeout);resolve(image);},'image/jpeg',captureLimit>960?.9:.94);
      });
      if(!blob)throw Error('Could not read the camera image.');
      if(scanId!==id||frameLimitReached||!['scanning','finishing'].includes(phase))return;
      const queuedAt=performance.now();
      frameTimings.jpeg_encoding_ms.push(queuedAt-encodeStarted);
      pendingFrames.push({frame,blob,queuedAt});
      // Keep both ends of a stall. Remove the interior sample that leaves
      // the shortest time gap so consecutive drops cannot erase a whole rim.
      if(pendingFrames.length>maxPendingFrames){
        let remove=1, shortest=Infinity;
        for(let i=1;i<pendingFrames.length-1;i++){
          const span=pendingFrames[i+1].frame.presentation_ms-pendingFrames[i-1].frame.presentation_ms;
          if(span<shortest){shortest=span;remove=i;}
        }
        pendingFrames.splice(remove,1);
        captureStats.skipped_while_busy++;
      }
      uploadFrames();
    })();
    encoding=task;
    task.then(()=>{if(encoding===task)encoding=null;},e=>{
      if(encoding===task)encoding=null;
      if(scanId!==id)return;
      captureFailure=e;
      if(phase==='scanning')void cancelScan(e.message);
    });
  }
  function uploadFrames() {
    if(inFlight||frameLimitReached||captureFailure||!pendingFrames.length)return;
    const id=scanId;
    const task=(async()=>{
      while(scanId===id&&pendingFrames.length&&['scanning','finishing'].includes(phase)){
        const {frame,blob,queuedAt}=pendingFrames.shift();
        const receivedFrames=await uploadFrame(id,frame,blob,queuedAt);
        if(receivedFrames>=maxSeconds*targetFps){
          frameLimitReached=true;
          break;
        }
      }
    })();
    inFlight=task;
    task.then(()=>{
      if(inFlight===task)inFlight=null;
      if(scanId!==id||!['scanning','finishing'].includes(phase))return;
      if(frameLimitReached){
        pendingFrames.length=0;
        if(phase==='scanning')void finishScan();
      } else {
        uploadFrames();
      }
    },e=>{
      if(inFlight===task)inFlight=null;
      if(scanId!==id)return;
      captureFailure=e;
      if(phase==='scanning')void cancelScan(e.message);
    });
  }
  async function uploadFrame(id,frame,blob,queuedAt) {
    const requestStarted=performance.now();
    frameTimings.upload_queue_ms.push(requestStarted-queuedAt);
    const options={method:'POST',headers:{
      'Content-Type':'image/jpeg','X-Frame-Metadata':JSON.stringify(frame),'X-Preview-Frame':String(lastEstimate)},body:blob};
    // The server de-duplicates identical frame IDs. Retry only a transient
    // transport failure, inside the original timeout, never a motor command.
    const url=`/api/live/${id}/frame`;
    let data;
    try { data=await cameraApi(url,options,5000); }
    catch(e){
      const remaining=5000-(performance.now()-requestStarted);
      if(e.name!=='TypeError'||remaining<250||scanId!==id||phase!=='scanning'||!stream)throw e;
      data=await cameraApi(url,options,remaining);
    }
    const requestMs=performance.now()-requestStarted;
    frameTimings.request_round_trip_ms.push(requestMs);
    captureStats.requests++;
    if(requestMs>1000/targetFps)captureStats.slow_requests++;
    captureStats.max_request_ms=Math.max(captureStats.max_request_ms,requestMs);
    if(!data.duplicate_frame){resolveFirstFrame?.(true);resolveFirstFrame=null;}
    if(phase==='scanning'){
      $('camera-clock').textContent=clock((performance.now()-started)/1000);
      $('camera-status').textContent=`SCANNING · ${data.received_fps||0} FPS RECEIVED`;
      if(data.estimate_frame!==lastEstimate){
        try { if(showResult(data.result,id,true))lastEstimate=data.estimate_frame; }
        catch(e){ $('camera-status').textContent='Recording · preview unavailable'; }
      }
      if (data.dino_preview?.lines?.length) {
        const panel = $('dino-live');
        panel.hidden = false;
        $('dino-live-status').textContent = 'DINOv2: possible surface texture in a recent preview. Final review follows the scan.';
        $('dino-live-report').hidden = true;
      } else {
        $('dino-live').hidden = true;
      }
    }
    return data.received_frames;
  }
  function finishDiagnostics(){
    const diagnostics={...captureStats};
    for(const [stage,samples] of Object.entries(frameTimings)){
      if(!samples.length)continue;
      samples.sort((a,b)=>a-b);
      diagnostics[stage]={samples:samples.length,mean:samples.reduce((sum,value)=>sum+value,0)/samples.length,
        p95:samples[Math.ceil(samples.length*.95)-1],max:samples[samples.length-1]};
    }
    return diagnostics;
  }
  async function finishScan(keepCamera=true) {
    if(phase!=='scanning')return;
    phase='finishing';stopCapture();if(!keepCamera||!cameraAlive())stopTracks();syncCameraControls();
    $('progress-panel').hidden=false;$('progress').removeAttribute('value');$('progress-text').textContent='Finishing your camera scan…';
    const id=scanId;
    const isFinishing=()=>phase==='finishing'&&scanId===id;
    let finished=false;
    try {
      if(encoding)await encoding;
      if(!isFinishing())return;
      uploadFrames();
      while(isFinishing()&&inFlight)await inFlight;
      if(captureFailure)throw captureFailure;
      if(!isFinishing())return;
      let data=await cameraApi(`/api/live/${id}/finish`,{method:'POST',headers:{'Content-Type':'application/json','Prefer':'respond-async'},
        body:JSON.stringify({capture_diagnostics:finishDiagnostics()})});
      while(isFinishing()&&data.status==='processing'){
        await delay(900);
        if(!isFinishing())return;
        data=await cameraApi(`/api/jobs/${id}`);
      }
      if(!isFinishing())return;
      if(data.status==='error'||data.status==='cancelled')throw Error(data.message);
      if(!showResult(data.result,id))throw Error('The scan finished without a count. Please start a new scan.');
      window.reviewCompletedLiveScan?.(id, data.result);
      scanId=null;phase=stream?'preview':'off';
      finished=true;
    } catch(e) {
      if(!isFinishing())return;
      await cameraApi(`/api/live/${id}/cancel`,{method:'POST'}).catch(()=>{});
      if(!isFinishing())return;
      scanId=null;phase=stream?'preview':'off';$('progress-panel').hidden=true;$('badge').textContent='SCAN NOT FINISHED';error(e.message);
      finished=true;
    } finally {if(finished){pendingFrames.length=0;encoding=null;if(stream)$('camera-status').textContent='PREVIEW · NOT SCANNING';setBusy(false);}}
  }
  async function cancelScan(message=null,keepCamera=true,notifyHardware=true) {
    if(!['scanning','finishing'].includes(phase))return;
    phase='cancelling';stopCapture();pendingFrames.length=0;encoding=null;if(!keepCamera||!cameraAlive())stopTracks();syncCameraControls();
    if(notifyHardware)window.onScanCancelled?.(message||'Cancelled with the camera button.');
    const id=scanId;
    try {if(inFlight)await inFlight.catch(()=>{});if(id)await cameraApi(`/api/live/${id}/cancel`,{method:'POST',headers:{'Prefer':'respond-async'}});}
    catch(e){message=message||e.message;}
    finally {
      scanId=null;jobId=null;phase=stream?'preview':'off';$('result').hidden=true;$('progress-panel').hidden=true;$('empty').hidden=false;
      $('badge').textContent='SCAN CANCELLED';if(message)error(message);if(stream)$('camera-status').textContent='PREVIEW · NOT SCANNING';setBusy(false);
    }
  }
  $('mode-upload').onclick=()=>selectMode('upload');$('mode-live').onclick=()=>selectMode('live');
  $('camera-enable').onclick=()=>enableCamera();$('camera-start').onclick=startScan;
  $('camera-finish').onclick=()=>finishScan();$('camera-cancel').onclick=()=>cancelScan();
  window.addEventListener('pagehide',()=>{stopReconnect();phase='cancelling';stopCapture();pendingFrames.length=0;stopTracks();if(scanId)navigator.sendBeacon(`/api/live/${scanId}/cancel`,'');});
  async function ensureReady() {
    if(mode!=='live'){if(busy)return false;selectMode('live');}
    if(cameraOpening)await cameraOpening;
    else if(phase==='off'&&!busy)await enableCamera();
    return phase==='preview'&&!busy;
  }
  function firstFrame() {return firstFrameResult;}
  window.cameraControl={phase:()=>phase,ensureReady,startScan,firstFrame,finishScan,cancelScan};
  // Keep the camera open: open it when the page loads, and again whenever a
  // camera is (re)connected while it is closed.
  async function autoOpen() {
    try {
      if(!navigator.mediaDevices?.enumerateDevices||!(await videoInputs()).length)return;
      if(mode!=='live')selectMode('live');
      if(phase==='off'&&!stream&&!busy)await enableCamera(true);
    } catch {/* The Enable camera button still works and reports the problem. */}
  }
  navigator.mediaDevices?.addEventListener?.('devicechange',()=>{if(reconnectTimer===null&&mode==='live'&&phase==='off'&&!stream&&!busy)void autoOpen();});
  void autoOpen();
  syncCameraControls();
})();
