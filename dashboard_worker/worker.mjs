import { DurableObject } from "cloudflare:workers";
import html from "./index.html";
export class Board extends DurableObject {
  updateViewers(exclude) {
    const observers=this.ctx.getWebSockets("observer");
    if(!observers.length)return;
    const devices=new Set();
    for(const ws of this.ctx.getWebSockets("viewer")){
      if(ws!==exclude && ws.readyState===1)devices.add(ws.deserializeAttachment());
    }
    const payload=JSON.stringify({viewers:devices.size});
    for(const ws of observers){
      if(ws!==exclude && ws.readyState===1)ws.send(payload);
    }
  }
  async fetch(req) {
    if(req.method==="POST"){
      const item={at:Date.now(),values:await req.json()};
      await this.ctx.storage.put("latest",item);
      const message=JSON.stringify(item);
      for(const ws of this.ctx.getWebSockets("viewer")){
        try {ws.send(message)} catch {ws.close(1011,"Reconnect")}
      }
      return new Response(null,{status:204});
    }
    const item=await this.ctx.storage.get("latest");
    if(req.headers.get("Upgrade")?.toLowerCase()==="websocket"){
      const [client,server]=Object.values(new WebSocketPair());
      const url=new URL(req.url);
      if(url.pathname==="/observe"){
        this.ctx.acceptWebSocket(server,["observer"]);
        this.updateViewers();
        return new Response(null,{status:101,webSocket:client});
      }
      const id=url.searchParams.get("id")||"";
      this.ctx.acceptWebSocket(server,["viewer"]);
      server.serializeAttachment(/^[a-f0-9-]{36}$/.test(id)?id:crypto.randomUUID());
      this.updateViewers();
      server.send(JSON.stringify({values:item && Date.now()-item.at<90000 ? item.values : null,
                                  age:item ? Date.now()-item.at : 0}));
      return new Response(null,{status:101,webSocket:client});
    }
    if(!item || Date.now()-item.at>90000) return new Response("Offline",{status:503,headers:{"Cache-Control":"no-store"}});
    return Response.json(item.values,{headers:{"Cache-Control":"no-store"}});
  }
  webSocketMessage(ws){ws.close(1008,"Read only")}
  webSocketClose(ws){this.updateViewers(ws); ws.close()}
  webSocketError(ws){this.updateViewers(ws); ws.close()}
}
export default {
  async fetch(req,env){
    const path=new URL(req.url).pathname;
    if(req.method==="GET" && ["/","/dashboard"].includes(path))
      return new Response(html,{headers:{"Content-Type":"text/html; charset=utf-8","Cache-Control":"no-cache","X-Content-Type-Options":"nosniff"}});
    if(path==="/publish" && req.method==="POST"){
      const auth=req.headers.get("Authorization")||"";
      const hash=await crypto.subtle.digest("SHA-256",new TextEncoder().encode(auth));
      if(Array.from(new Uint8Array(hash),x=>x.toString(16).padStart(2,"0")).join("")!==env.KEY_HASH)
        return new Response("Denied",{status:403});
      if(Number(req.headers.get("content-length")||Infinity)>2048) return new Response(null,{status:413});
      const v=await req.json().catch(()=>null);
      if(typeof v?.plate_size!=="string" || v.plate_size.length>100 || Object.keys(v).some(k=>!["plate_size","total_production","current_count","total_correct","total_wrong","verified_stack_size","total_verified_target","daily_production","daily_verified_stacks"].includes(k)) ||
        (("daily_production" in v || "daily_verified_stacks" in v) &&
         !["daily_production","daily_verified_stacks"].every(k=>Number.isSafeInteger(v[k]) && v[k]>=0)) ||
        (("verified_stack_size" in v || "total_verified_target" in v) &&
         (!Number.isSafeInteger(v.verified_stack_size) || v.verified_stack_size<1 || v.verified_stack_size>10000 ||
          !Number.isSafeInteger(v.total_verified_target) || v.total_verified_target<0)) ||
        !["total_production","current_count","total_correct","total_wrong"].every(k=>Number.isSafeInteger(v[k]) && v[k]>=0))
        return new Response(null,{status:400});
      return env.BOARD.getByName("production").fetch("https://internal/",{method:"POST",body:JSON.stringify(v)});
    }
    if(path==="/observe" && req.method==="GET" && req.headers.get("Upgrade")?.toLowerCase()==="websocket"){
      const token=new URL(req.url).searchParams.get("ticket")||"";
      const [expires,signature]=token.split(".");
      if(!env.VIEWER_KEY || !/^\d{10}\.[0-9a-f]{64}$/.test(token) || Number(expires)*1000<Date.now())
        return new Response("Denied",{status:403});
      const enc=new TextEncoder();
      const key=await crypto.subtle.importKey("raw",enc.encode(env.VIEWER_KEY.trim()),{name:"HMAC",hash:"SHA-256"},false,["verify"]);
      const bytes=Uint8Array.from(signature.match(/../g),x=>parseInt(x,16));
      if(!await crypto.subtle.verify("HMAC",key,bytes,enc.encode(expires)))return new Response("Denied",{status:403});
      return env.BOARD.getByName("production").fetch(req);
    }
    if(path==="/live" && req.method==="GET" && req.headers.get("Upgrade")?.toLowerCase()==="websocket")
      return env.BOARD.getByName("production").fetch(req);
    if(path==="/snapshot" && req.method==="GET") return env.BOARD.getByName("production").fetch("https://internal/");
    return new Response("Not found",{status:404});
  }
};
