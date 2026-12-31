// Browser API mocks exercise camera controls without accessing a real camera.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import test from 'node:test';

function setup({fetchFailures=0,deny=false,holdFrame=false,pendingPreview=false,trackingStatus='tracking_ok',nullFinish=false,videoFrames=false,
  hardware=false,backgroundFinish=false,holdCamera=false,devices=[{kind:'videoinput',deviceId:'cam1',label:'Test USB camera'}],storage=new Map()}={}) {
  const elements=new Map(), requests=[], timers=new Map(), tracks=[], frameMetadata=[], callbacks=new Map();
  const hardwareEvents=new Map(), commands=[];
  let timerId=0, frames=0, releaseFrame=null, releaseCamera=null, now=1000, startPayload, finishPayload, uploaded;
  class Element {
    constructor(){this.hidden=false;this.disabled=false;this.value='';this.style={};this.dataset={};this.textContent='';this.children=[];this.firstChild={textContent:''};this.videoWidth=640;this.videoHeight=360;}
    addEventListener(){} setAttribute(k,v){this[k]=v;} removeAttribute(k){delete this[k];}
    replaceChildren(){this.children=[];} appendChild(v){this.children.push(v);}
    play(){return Promise.resolve();}
    getContext(){return {drawImage(){}};}
    toBlob(callback){callback({type:'image/jpeg',size:100});}
  }
  const template=fs.readFileSync(new URL('../templates/index.html',import.meta.url),'utf8');
  for(const match of template.matchAll(/id="([^"]+)"/g))elements.set(match[1],new Element());
  if(videoFrames){
    const view=elements.get('camera-video');
    view.requestVideoFrameCallback=callback=>{const id=++timerId;callbacks.set(id,callback);return id;};
    view.cancelVideoFrameCallback=id=>callbacks.delete(id);
  }
  for(const [id,value] of Object.entries({left:38.75,right:78,threshold:221,min_gap:21,prominence:.2,shadow_strength:.65}))elements.get(id).value=String(value);
  elements.get('detector-mode').value=template.match(/<option value="([^"]+)" selected>/)[1];
  elements.get('live-preview-enabled').checked=true;
  const result=()=>({count:15,warnings:['Review the rims'],sampled_frames:frames,provisional:true,tracking_status:trackingStatus});
  const context={console,AbortController,Date,Promise,performance:{now:()=>now},
    FormData:class {append(field,file){this.field=field;this.file=file;}},
    EventSource:class {addEventListener(name,handler){hardwareEvents.set(name,handler);}close(){}},
    document:{getElementById:id=>{assert.ok(elements.has(id),id);return elements.get(id);},createElement:()=>new Element()},
    localStorage:{getItem:key=>storage.get(key),setItem:(key,value)=>storage.set(key,value)},
    navigator:{locks:{request:async(name,callback)=>callback()},sendBeacon:(url)=>requests.push(url),mediaDevices:{
      getUserMedia:async constraints=>{
        assert.equal(constraints.audio,false);
        if(deny)throw Object.assign(new Error('denied'),{name:'NotAllowedError'});
        if(holdCamera)await new Promise(resolve=>{releaseCamera=resolve;});
        const track={stopped:false,onended:null,stop(){this.stopped=true;},getSettings:()=>({deviceId:constraints.video.deviceId.exact})};tracks.push(track);
        return {getTracks:()=>[track],getVideoTracks:()=>[track]};
      },enumerateDevices:async()=>devices}},
    setTimeout:(fn,delay)=>{const id=++timerId;timers.set(id,{fn,delay});return id;},clearTimeout:id=>timers.delete(id),addEventListener(){},
    fetch:async(url,options)=>{
      requests.push(url);
      let data;
      if(url==='/api/upload'){
        uploaded=options.body;
        data={id:'upload-1',preview:'/files/upload-1/preview.jpg',
          ...(uploaded.field==='image'?{image:{width:900,height:1200}}:{video:{width:900,height:1200,duration:8,fps:30}})};
      } else if(url==='/api/live/start'){
        startPayload=JSON.parse(options.body);
        data={id:'scan-1',max_seconds:120,target_fps:30};
      }
      else if(url.endsWith('/frame')){
        frames++;frameMetadata.push(JSON.parse(options.headers['X-Frame-Metadata']));
        if(fetchFailures-->0)throw new TypeError('Failed to fetch');
        if(holdFrame)await new Promise(resolve=>{releaseFrame=resolve;});
        data={result:pendingPreview?null:result(),estimate_frame:pendingPreview?0:frames,received_frames:frames,received_fps:29.5};
      } else if(url.endsWith('/finish')){
        finishPayload=JSON.parse(options.body);
        data=backgroundFinish?{status:'processing'}:{result:nullFinish?null:{...result(),provisional:false}};
      }
      else if(url==='/api/jobs/scan-1')data={status:'complete',result:{...result(),provisional:false}};
      else if(url.endsWith('/cancel'))data={status:'cancelled'};
      else if(url==='/api/hardware/status')data={enabled:true,connected:true};
      else if(url==='/api/hardware/command'){commands.push(JSON.parse(options.body).cmd);data={ok:true};}
      else throw Error(`Unexpected request ${url}`);
      return {ok:true,json:async()=>data};
    }};
  context.window=context;vm.createContext(context);
  for(const file of ['app.js','camera.js',...(hardware?['hardware.js']:[])])vm.runInContext(fs.readFileSync(new URL('../static/'+file,import.meta.url),'utf8'),context);
  const click=async id=>{assert.equal(elements.get(id).disabled,false,`${id} enabled`);await elements.get(id).onclick();};
  const flush=()=>new Promise(resolve=>setImmediate(resolve));
  const present=(at, metadata)=>{
    assert.equal(callbacks.size,1);
    const [[id,callback]]=callbacks;callbacks.delete(id);now=at;
    callback(now,{presentationTime:at,...metadata});
  };
  return {elements,requests,tracks,timers,callbacks,click,flush,present,frameMetadata,
    releaseCamera:()=>{assert.ok(releaseCamera);releaseCamera();},
    commands,hardwareEvent:(type,detail='',age_ms=0,seq=1)=>hardwareEvents.get('hw')({data:JSON.stringify({type,detail,age_ms,seq})}),
    setTime:at=>{now=at;},startPayload:()=>startPayload,finishPayload:()=>finishPayload,uploaded:()=>uploaded,firstFrame:context.cameraControl.firstFrame,
    renderResult:context.showResult,releaseFrame:()=>{assert.ok(releaseFrame);releaseFrame();}};
}

test('the upload picker accepts an image or a video and shows its preview',async()=>{
  const ui=setup();await ui.flush();await ui.click('mode-upload');
  const picker=ui.elements.get('video');
  for(const [name, field, details] of [
    ['stack.PNG','image','900 × 1200 · Image'],
    ['stack.mp4','video','900 × 1200 · 8.0 seconds · 30.0 fps'],
  ]){
    await picker.onchange({target:{files:[{name}]}});
    assert.equal(ui.uploaded().field,field);
    assert.equal(ui.uploaded().file.name,name);
    assert.equal(ui.elements.get('video-info').textContent,details);
    assert.equal(ui.elements.get('preview-section').hidden,false);
  }
});

test('a live scan uses adaptive grayscale by default and can turn count previews off',async()=>{
  const ui=setup({pendingPreview:true});
  await ui.click('mode-live');await ui.click('camera-enable');
  ui.elements.get('live-preview-enabled').checked=false;
  await ui.click('camera-start');await ui.flush();
  assert.equal(ui.startPayload().binary_mode,false);
  assert.equal(ui.startPayload().rim_tracing,false);
  assert.equal(ui.startPayload().binary_mode,false);
  assert.equal(ui.startPayload().preview_enabled,false);
  await ui.click('camera-finish');
  assert.equal(ui.elements.get('total').textContent,15);
});

test('adjusting the threshold selects fixed black and white counting with the chosen cutoff',async()=>{
  const ui=setup();await ui.flush();
  const slider=ui.elements.get('threshold');
  slider.value='205';
  slider.oninput();
  assert.equal(ui.elements.get('detector-mode').value,'binary');
  assert.equal(ui.elements.get('threshold-value').textContent,'205');
  await ui.click('reset');
  assert.equal(ui.elements.get('detector-mode').value,'adaptive');
  assert.equal(Number(slider.value),221);

  slider.value='233';
  slider.oninput();
  await ui.click('camera-start');
  assert.equal(ui.startPayload().threshold,233);
  assert.equal(ui.startPayload().binary_mode,true);
  assert.equal(ui.startPayload().rim_tracing,false);
});

test('only one tab starts a scan for the same HOMED event',async()=>{
  const storage=new Map();
  const first=setup({hardware:true,storage}), second=setup({hardware:true,storage});
  await first.flush();
  first.hardwareEvent('HOMED');
  second.hardwareEvent('HOMED');
  await first.flush();
  second.hardwareEvent('HOMED','',500);
  await second.flush();
  assert.deepEqual(first.commands,['GO']);
  assert.equal(second.requests.includes('/api/live/start'),false);
  assert.deepEqual(second.commands,[]);
});

test('hardware startup retains the specific camera validation error',async()=>{
  const ui=setup({hardware:true});await ui.flush();
  ui.elements.get('right').value='40';
  ui.hardwareEvent('HOMED');await ui.flush();
  assert.match(ui.elements.get('error').textContent,/at least 8%/);
  assert.deepEqual(ui.commands,['STOP']);
});

test('HOMED waits for a camera already opening and only sends GO after a frame',async()=>{
  const ui=setup({hardware:true,holdCamera:true,holdFrame:true});await ui.flush();
  ui.hardwareEvent('HOMED');await ui.flush();
  assert.deepEqual(ui.commands,[]);
  ui.releaseCamera();await ui.flush();
  assert.equal(ui.frameMetadata.length,1);
  assert.deepEqual(ui.commands,[]);
  ui.releaseFrame();await ui.flush();
  assert.deepEqual(ui.commands,['GO']);
});

test('STOP is sent immediately when cancellation has a frame request in flight',async()=>{
  const ui=setup({hardware:true,holdFrame:true});await ui.flush();
  await ui.click('camera-start');await ui.flush();
  const cancelled=ui.click('camera-cancel');
  assert.deepEqual(ui.commands,['STOP']);
  assert.equal(ui.requests.includes('/api/live/scan-1/cancel'),false);
  ui.releaseFrame();await cancelled;
  assert.ok(ui.requests.includes('/api/live/scan-1/cancel'));
});

test('a fault during the first frame prevents a late GO command',async()=>{
  const ui=setup({hardware:true,holdFrame:true});await ui.flush();
  ui.hardwareEvent('HOMED');await ui.flush();
  assert.equal(ui.frameMetadata.length,1);
  ui.hardwareEvent('FAULT','NO_PC_ACK');
  ui.releaseFrame();await ui.flush();
  assert.deepEqual(ui.commands,[]);
  assert.equal(ui.elements.get('hardware-status').dataset.state,'fault');
  assert.match(ui.elements.get('hardware-status').textContent,/camera was not ready in time/i);
});

test('camera finish polls a background job until the final count is available',async()=>{
  const ui=setup({backgroundFinish:true});await ui.flush();
  await ui.click('camera-start');await ui.flush();
  const finishing=ui.click('camera-finish');await ui.flush();
  assert.equal(ui.elements.get('camera-enable').disabled,true);
  const poll=[...ui.timers.values()].find(timer=>timer.delay===900);
  assert.ok(poll);
  poll.fn();await finishing;
  assert.equal(ui.elements.get('badge').textContent,'COUNT COMPLETE');
});

test('live estimate, finish, camera release and final download controls',async()=>{
  const ui=setup();await ui.click('mode-live');await ui.click('camera-enable');
  assert.equal(ui.elements.get('camera-start').disabled,false);
  await ui.click('camera-start');await ui.flush();
  assert.equal(ui.elements.get('total').textContent,15);
  assert.equal(ui.elements.get('count-kind').textContent,'live estimate');
  assert.deepEqual(ui.frameMetadata,[{id:1,clock:'browser_sample',timestamp_ms:1000,presentation_ms:1000}]);
  assert.equal(ui.elements.get('downloads').hidden,true);
  assert.equal(ui.elements.get('mode-upload').disabled,true);
  await ui.click('camera-finish');
  assert.ok(ui.requests.includes('/api/live/scan-1/finish'));
  assert.equal(ui.elements.get('badge').textContent,'COUNT COMPLETE');
  assert.equal(ui.elements.get('downloads').hidden,false);
  assert.equal(ui.tracks[0].stopped,true);
  assert.equal(ui.elements.get('mode-upload').disabled,false);
  assert.equal(ui.finishPayload().capture_diagnostics.method,'timer');
  assert.equal('missed_presented_frames' in ui.finishPayload().capture_diagnostics,false);
});

test('video frame callbacks separate missed presentations, repeats, and upload backpressure',async()=>{
  const ui=setup({videoFrames:true,holdFrame:true});
  await ui.click('mode-live');await ui.click('camera-enable');await ui.click('camera-start');
  let firstReceived=false;
  const firstFrame=ui.firstFrame().then(received=>{firstReceived=received;});
  assert.equal(ui.frameMetadata.length,0);
  ui.present(1000,{presentedFrames:10,captureTime:985});
  await ui.flush();
  ui.present(1032,{presentedFrames:11,captureTime:1017});await ui.flush();
  ui.present(1100,{presentedFrames:13,captureTime:1085});await ui.flush();
  ui.present(1133,{presentedFrames:14,captureTime:1085});
  assert.equal(firstReceived,false);
  assert.deepEqual(ui.frameMetadata,[{id:10,clock:'camera_capture',timestamp_ms:985,presentation_ms:1000}]);
  ui.setTime(1140);ui.releaseFrame();await firstFrame;await ui.flush();
  assert.equal(firstReceived,true);
  assert.deepEqual(ui.frameMetadata.map(frame=>frame.id),[10,11]);
  const finishing=ui.click('camera-finish');
  assert.equal(ui.callbacks.size,0);
  ui.setTime(1148);ui.releaseFrame();await ui.flush();
  assert.deepEqual(ui.frameMetadata.map(frame=>frame.id),[10,11,13]);
  ui.setTime(1156);ui.releaseFrame();await finishing;
  assert.deepEqual(ui.finishPayload().capture_diagnostics,{
    method:'video_frame_callback',requests:3,slow_requests:1,max_request_ms:140,
    missed_presented_frames:1,repeated_frames:1,skipped_while_busy:0,skipped_for_rate_limit:0,
    long_source_gaps:0,max_source_gap_ms:68,
    jpeg_encoding_ms:{samples:3,mean:0,p95:0,max:0},
    upload_queue_ms:{samples:3,mean:52,p95:108,max:108},
    request_round_trip_ms:{samples:3,mean:52,p95:140,max:140},
  });
});

test('a sustained upload stall preserves both ends and distributes skipped samples',async()=>{
  const ui=setup({videoFrames:true,holdFrame:true});
  await ui.click('mode-live');await ui.click('camera-enable');await ui.click('camera-start');
  for(let id=1;id<=16;id++){
    ui.present(1000+(id-1)*33,{presentedFrames:id,captureTime:985+(id-1)*33});await ui.flush();
  }
  assert.deepEqual(ui.frameMetadata.map(frame=>frame.id),[1]);
  const finished=ui.click('camera-finish');
  for(let i=0;i<8;i++){ui.releaseFrame();await ui.flush();}
  ui.releaseFrame();await finished;
  assert.deepEqual(ui.frameMetadata.map(frame=>frame.id),[1,2,4,6,8,10,12,14,16]);
  assert.equal(ui.finishPayload().capture_diagnostics.skipped_while_busy,7);
});

test('video frame telemetry falls back to presentation and media timestamps',async()=>{
  const ui=setup({videoFrames:true});
  await ui.click('mode-live');await ui.click('camera-enable');await ui.click('camera-start');
  ui.present(1000,{presentedFrames:20,mediaTime:0});await ui.flush();
  ui.present(1034,{presentedFrames:21,mediaTime:.034});await ui.flush();
  assert.deepEqual(ui.frameMetadata,[
    {id:20,clock:'presentation',timestamp_ms:1000,presentation_ms:1000},
    {id:21,clock:'media_time',timestamp_ms:34,presentation_ms:1034},
  ]);
  await ui.click('camera-cancel');
});

test('a stalled video callback releases the scanner handshake without accepting a frame',async()=>{
  const ui=setup({videoFrames:true});
  await ui.click('mode-live');await ui.click('camera-enable');await ui.click('camera-start');
  const firstFrame=ui.firstFrame();
  const watchdog=[...ui.timers.values()].find(timer=>timer.delay===1000);
  ui.setTime(6000);watchdog.fn();await ui.flush();
  assert.equal(await firstFrame,false);
  assert.equal(ui.callbacks.size,0);
  assert.ok(ui.requests.includes('/api/live/scan-1/cancel'));
  assert.match(ui.elements.get('error').textContent,/stopped delivering new frames/);
});

test('cancelling stops the camera and releases the server session',async()=>{
  const ui=setup();await ui.click('mode-live');await ui.click('camera-enable');await ui.click('camera-start');await ui.flush();
  await ui.click('camera-cancel');
  assert.ok(ui.requests.includes('/api/live/scan-1/cancel'));
  assert.equal(ui.tracks[0].stopped,true);
  assert.equal(ui.elements.get('badge').textContent,'SCAN CANCELLED');
  assert.equal(ui.elements.get('result').hidden,true);
});

test('permission denial leaves controls usable and creates no scan',async()=>{
  const ui=setup({deny:true});await ui.click('mode-live');await ui.click('camera-enable');
  assert.match(ui.elements.get('error').textContent,/permission was denied/);
  assert.equal(ui.elements.get('camera-start').disabled,true);
  assert.equal(ui.elements.get('mode-upload').disabled,false);
  assert.equal(ui.requests.length,0);
});

test('a disconnected camera cancels an active scan',async()=>{
  const ui=setup();await ui.click('mode-live');await ui.click('camera-enable');await ui.click('camera-start');await ui.flush();
  ui.tracks[0].onended();await ui.flush();
  assert.ok(ui.requests.includes('/api/live/scan-1/cancel'));
  assert.equal(ui.elements.get('badge').textContent,'SCAN CANCELLED');
  assert.match(ui.elements.get('error').textContent,/disconnected/);
});

test('finish waits for the pending camera frame before finalizing',async()=>{
  const ui=setup({holdFrame:true});await ui.click('mode-live');await ui.click('camera-enable');await ui.click('camera-start');await ui.flush();
  const finishing=ui.click('camera-finish');
  assert.equal(ui.tracks[0].stopped,true);
  assert.equal(ui.requests.includes('/api/live/scan-1/finish'),false);
  ui.releaseFrame();await finishing;
  assert.equal(ui.requests.includes('/api/live/scan-1/finish'),true);
  assert.equal(ui.elements.get('badge').textContent,'COUNT COMPLETE');
});

test('camera capture continues before the first background estimate is ready',async()=>{
  const ui=setup({pendingPreview:true});await ui.click('mode-live');await ui.click('camera-enable');await ui.click('camera-start');await ui.flush();
  assert.match(ui.elements.get('camera-status').textContent,/29.5 FPS/);
  assert.equal(ui.elements.get('camera-finish').hidden,false);
  assert.ok([...ui.timers.values()].some(timer=>timer.delay<40));
  await ui.click('camera-cancel');
});

test('unreliable final scan is not displayed as a normal completed count',async()=>{
  const ui=setup({trackingStatus:'unreliable'});await ui.click('mode-live');await ui.click('camera-enable');await ui.click('camera-start');await ui.flush();await ui.click('camera-finish');
  assert.equal(ui.elements.get('badge').textContent,'UNRELIABLE SCAN');
  assert.equal(ui.elements.get('count-kind').textContent,'unreliable estimate');
  assert.equal(ui.elements.get('count-subtitle').textContent,'Recount required');
});

test('an incomplete estimate can continue scanning but finishing it requires a recount',async()=>{
  const ui=setup({trackingStatus:'incomplete'});await ui.click('mode-live');await ui.click('camera-enable');await ui.click('camera-start');await ui.flush();
  assert.equal(ui.elements.get('badge').textContent,'LIVE ESTIMATE');
  await ui.click('camera-finish');
  assert.equal(ui.elements.get('badge').textContent,'INCOMPLETE SCAN');
  assert.equal(ui.elements.get('count-subtitle').textContent,'Recount required');
  assert.equal(ui.elements.get('downloads').hidden,false);
});

test('renderer skips pending or malformed counts and accepts a real zero',()=>{
  const ui=setup();
  for(const result of [null,undefined,{}, {count:null},{count:-1}])assert.equal(ui.renderResult(result,'scan-1'),false);
  assert.equal(ui.elements.get('total').textContent,'');
  assert.equal(ui.renderResult({count:0,warnings:[]},'scan-1'),true);
  assert.equal(ui.elements.get('total').textContent,0);
});

test('a missing final count gives a clear error instead of dereferencing null',async()=>{
  const ui=setup({nullFinish:true});await ui.click('mode-live');await ui.click('camera-enable');await ui.click('camera-start');await ui.flush();await ui.click('camera-finish');
  assert.match(ui.elements.get('error').textContent,/finished without a count/);
  assert.doesNotMatch(ui.elements.get('error').textContent,/Cannot read properties/);
  assert.equal(ui.tracks[0].stopped,true);
});

test('YOLO toggles share visibility and preserve numbered results',async()=>{
  const ui=setup();await ui.flush();
  const get=id=>ui.elements.get(id);
  ui.renderResult({count:25,ridge_details:{yolo:{mask_layer:true}}},'scan-a');
  const original=get('numbered').src;
  const layer=get('mask-layer');
  layer.onload();
  assert.equal(layer.hidden,false);
  await ui.click('toggle-masks');
  assert.equal(layer.hidden,true);
  assert.equal(get('zoom-masks')['aria-pressed'],'false');
  await ui.click('zoom-masks');
  assert.equal(layer.hidden,false);
  assert.equal(get('numbered').src,original);
  assert.equal(Number(get('total').textContent),25);
  ui.renderResult({count:5},'scan-b');
  assert.equal(layer.hidden,true);
  assert.equal(get('mask-tools').hidden,true);
});

test('review summary uses final rim numbers and clears on a plain scan',async()=>{
  const ui=setup();await ui.flush();
  const summary=ui.elements.get('validation-info');
  ui.renderResult({count:3,edge_rows:[120,160,190],uncertain_rims:[3],
    ridge_details:{yolo:{status:'ok',matches:[{},{}],review:[160],instances:3,suppressed:[]}}},'review');
  assert.match(summary.textContent,/Uncertain rims 3/);
  assert.match(summary.textContent,/Rims without a mask match 2/);
  assert.match(summary.textContent,/Unmatched masks 1/);
  ui.renderResult({count:1},'plain');
  assert.equal(summary.hidden,true);
});

test('camera selection survives reordering and never silently falls back',async()=>{
  const storage=new Map();
  const devices=['a','b'].map(deviceId=>({kind:'videoinput',deviceId,label:'USB Camera '+deviceId}));
  const ui=setup({storage,devices});await ui.flush();
  const picker=ui.elements.get('camera-device');
  picker.value='b';await picker.onchange();
  assert.equal(ui.tracks[0].stopped,true);
  assert.equal(ui.tracks[1].getSettings().deviceId,'b');
  const again=setup({storage,devices:[devices[0],devices[1]]});await again.flush();
  assert.equal(again.tracks[0].getSettings().deviceId,'b');
  const moved=setup({storage,devices:[devices[1],devices[0]]});await moved.flush();
  assert.equal(moved.tracks[0].getSettings().deviceId,'b');
  const missing=setup({storage,devices:[devices[0]]});await missing.flush();
  assert.equal(missing.tracks.length,0);
  const renewed=setup({storage,devices:[devices[0],{...devices[1],deviceId:'c'}]});await renewed.flush();
  assert.equal(renewed.tracks[0].getSettings().deviceId,'c');
});

test('a transient frame failure repeats the same ID before one GO',async()=>{
  const ui=setup({hardware:true,fetchFailures:1});await ui.flush();
  ui.hardwareEvent('HOMED');await ui.flush();
  assert.equal(ui.frameMetadata.length,2);
  assert.deepEqual(ui.frameMetadata[0],ui.frameMetadata[1]);
  assert.deepEqual(ui.commands,['GO']);
});
test('persistent frame failure stops and preserves the browser reason',async()=>{
  const ui=setup({hardware:true,fetchFailures:2});await ui.flush();
  ui.hardwareEvent('HOMED');await ui.flush();
  ui.hardwareEvent('FAULT','PC_STOP');await ui.flush();
  assert.deepEqual(ui.commands,['STOP']);
  assert.match(ui.elements.get('hardware-status').textContent,/Failed to fetch/);
});

test('USB loss stops once and restores only preview after the selected camera returns',async()=>{
  const devices=[{kind:'videoinput',deviceId:'usb',label:'USB Camera'}];
  const ui=setup({hardware:true,devices});await ui.flush();
  ui.hardwareEvent('HOMED');await ui.flush();
  const original=devices.shift();
  devices.push({kind:'videoinput',deviceId:'other',label:'Integrated camera'});
  await ui.tracks[0].onended();await ui.flush();
  ui.hardwareEvent('FAULT','PC_STOP');await ui.flush();
  assert.match(ui.elements.get('hardware-status').textContent,/Camera disconnected/);
  await [...ui.timers.values()].find(t=>t.delay===1200).fn();
  assert.equal(ui.tracks.length,1);
  devices.push(original);
  await [...ui.timers.values()].find(t=>t.delay===2000).fn();
  assert.equal(ui.tracks[1].getSettings().deviceId,'usb');
  assert.match(ui.elements.get('camera-status').textContent,/PREVIEW ONLY/);
  assert.deepEqual(ui.commands,['GO','STOP']);
  assert.equal(ui.requests.filter(x=>x==='/api/live/start').length,1);
  assert.ok(!ui.requests.some(x=>x.endsWith('/finish')));
});
