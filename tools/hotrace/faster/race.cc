// usage: race faster|f2 <keys> <threads> <ops/thread in stream> <stream> <write%> <warm s> <run s> <ckpt every ms, 0=never> <dir>
#include <atomic>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include "core/faster.h"
#include "core/f2.h"
#include "device/file_system_disk.h"
using namespace FASTER::core;
typedef FASTER::environment::UringIoHandler handler_t;
typedef FASTER::device::FileSystemDisk<handler_t, 1073741824ull> disk_t;
#ifndef VALUE
#define VALUE 64
#endif
constexpr size_t VAL=VALUE;
struct Key{ uint64_t k; Key(uint64_t x):k(x){} static constexpr uint32_t size(){return sizeof(Key);}
  KeyHash GetHash()const{return KeyHash{FasterHashHelper<uint64_t>::compute(k)};}
  bool operator==(const Key&o)const{return k==o.k;} bool operator!=(const Key&o)const{return k!=o.k;} };
// 64 bytes cannot be written atomically, so in-place updates use a per-record sequence lock.
#if VALUE==8
struct Value{ std::atomic<uint64_t> v; Value():v(0){} Value(const Value&o){v=o.v.load(std::memory_order_relaxed);} static constexpr uint32_t size(){return sizeof(Value);} };
#else
struct Value{ std::atomic<uint64_t> seq; char d[VAL]; Value():seq(0){} Value(const Value&o){seq=0;memcpy(d,o.d,VAL);} static constexpr uint32_t size(){return sizeof(Value);} };
#endif
static std::atomic<uint64_t> bad{0};
struct ReadCtx:IAsyncContext{ typedef Key key_t; typedef Value value_t; Key k; char out[VAL];
  ReadCtx(uint64_t x):k(x){} ReadCtx(const ReadCtx&o):k(o.k){} const Key&key()const{return k;}
#if VALUE==8
  void check(){uint64_t x;memcpy(&x,out,8); if((x&0xFFFFFF)!=k.k)bad++;}
  void Get(const Value&v){uint64_t x=v.v.load(std::memory_order_relaxed);memcpy(out,&x,8);check();}
  void GetAtomic(const Value&v){uint64_t x=v.v.load(std::memory_order_acquire);memcpy(out,&x,8);check();}
#else
  void check(){uint64_t x;memcpy(&x,out,8); if(x!=k.k)bad++;}
  void Get(const Value&v){memcpy(out,v.d,VAL);check();}
  void GetAtomic(const Value&v){for(;;){uint64_t a=v.seq.load(std::memory_order_acquire); if(a&1){_mm_pause();continue;} memcpy(out,v.d,VAL); std::atomic_thread_fence(std::memory_order_acquire); if(v.seq.load(std::memory_order_relaxed)==a)break;}check();}
#endif
  Status DeepCopy_Internal(IAsyncContext*&c){return IAsyncContext::DeepCopy_Internal(*this,c);} };
struct UpCtx:IAsyncContext{ typedef Key key_t; typedef Value value_t; Key k; char in[VAL];
#if VALUE==8
  UpCtx(uint64_t x,uint64_t ver):k(x){uint64_t y=ver<<24|x;memcpy(in,&y,8);} UpCtx(const UpCtx&o):k(o.k){memcpy(in,o.in,VAL);} const Key&key()const{return k;}
#else
  UpCtx(uint64_t x,uint64_t ver):k(x){memset(in,'m',VAL);memcpy(in,&x,8);memcpy(in+8,&ver,8);} UpCtx(const UpCtx&o):k(o.k){memcpy(in,o.in,VAL);} const Key&key()const{return k;}
#endif
  static constexpr uint32_t value_size(){return sizeof(Value);}
#if VALUE==8
  void Put(Value&v){uint64_t x;memcpy(&x,in,8);v.v.store(x,std::memory_order_relaxed);}
  bool PutAtomic(Value&v){uint64_t x;memcpy(&x,in,8);v.v.store(x,std::memory_order_release);return true;}
#else
  void Put(Value&v){v.seq=0;memcpy(v.d,in,VAL);}
  bool PutAtomic(Value&v){uint64_t a=v.seq.load(std::memory_order_relaxed);for(;;){ if(a&1){_mm_pause();a=v.seq.load(std::memory_order_relaxed);continue;} if(v.seq.compare_exchange_weak(a,a+1,std::memory_order_acquire))break;} memcpy(v.d,in,VAL); v.seq.store(a+2,std::memory_order_release); return true;}
#endif
  Status DeepCopy_Internal(IAsyncContext*&c){return IAsyncContext::DeepCopy_Internal(*this,c);} };
static uint64_t now(){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static std::atomic<uint64_t> ckpts{0};
static bool ckpt(FasterKv<Key,Value,disk_t>&s,Guid&g){return s.Checkpoint(nullptr,[](Status r,uint64_t){if(r==Status::Ok)ckpts++;},g);}
template<class S> static bool ckpt(S&s,Guid&g){return s.Checkpoint([](Status r,uint64_t){if(r==Status::Ok)ckpts++;},g);}
static void pct(const char*n,std::vector<uint32_t>&v){ if(v.empty())return; std::sort(v.begin(),v.end()); auto p=[&](double q){return v[std::min(v.size()-1,(size_t)(v.size()*q))];}; printf("%s p50=%u p99=%u p99.9=%u max=%u ns\n",n,p(.5),p(.99),p(.999),v.back());}
template<class S> int run(S&store,char**v){
  uint64_t n=atoll(v[2]),T=atoll(v[3]),m=atoll(v[4]); int w=atoi(v[6]); double warm=atof(v[7]),secs=atof(v[8]); int every=atoi(v[9]);
  std::vector<uint32_t> ops(T*m); FILE*f=fopen(v[5],"rb"); if(!f||fread(ops.data(),4,ops.size(),f)!=ops.size()){puts("bad stream");return 1;} fclose(f);
  { uint64_t t0=now(); std::vector<std::thread> th; for(uint64_t t=0;t<8;t++)th.emplace_back([&,t]{store.StartSession(); uint64_t c=0; for(uint64_t i=t;i<n;i+=8){UpCtx u{i,0}; store.Upsert(u,[](IAsyncContext*c,Status){CallbackContext<UpCtx> x{c};},1); if(++c%64==0){store.Refresh(); if(c%1600==0)store.CompletePending(false);}} store.CompletePending(true); store.StopSession();}); for(auto&x:th)x.join(); printf("load=%.2fs\n",(now()-t0)/1e9);}
  std::atomic<int> phase{0}; std::vector<uint64_t> cnt(T*8); std::vector<std::vector<uint32_t>> R(T),W(T); std::vector<std::thread> th;
  for(uint64_t t=0;t<T;t++)th.emplace_back([&,t]{ store.StartSession(); uint32_t*o=&ops[t*m]; uint64_t c=0,done=0; bool on=false;
    for(;;c++){ if(c%64==0){store.Refresh(); if(c%1600==0)store.CompletePending(false); int p=phase.load(std::memory_order_relaxed); if(p==2)break; if(p==1&&!on){on=true;done=0;}}
      uint32_t x=o[c%m]; uint64_t id=x&0xFFFFFF; bool wr=(int)(x>>24)<w, s=on&&c%127==0; uint64_t t0=s?now():0;
      if(wr){UpCtx u{id,c}; Status r=store.Upsert(u,[](IAsyncContext*c,Status r){CallbackContext<UpCtx> x{c}; if(r!=Status::Ok)bad++;},1); if(r!=Status::Ok&&r!=Status::Pending)bad++;}
      else{ReadCtx r{id}; Status q=store.Read(r,[](IAsyncContext*c,Status r){CallbackContext<ReadCtx> x{c}; if(r!=Status::Ok)bad++;},1); if(q!=Status::Ok&&q!=Status::Pending)bad++;}
      if(s)(wr?W:R)[t].push_back((uint32_t)std::min<uint64_t>(now()-t0,~0u)); done++; }
    cnt[t*8]=done; store.CompletePending(true); store.StopSession(); });
  auto wait=[&](double s){ uint64_t end=now()+(uint64_t)(s*1e9),last=now(); while(now()<end){std::this_thread::sleep_for(std::chrono::milliseconds(5)); if(every&&now()-last>=every*1000000ull){Guid g; try{if(ckpt(store,g))last=now();}catch(const std::runtime_error&){/* busy compacting: retry */}}}};
  wait(warm); uint64_t t0=now(); phase=1; wait(secs); phase=2; uint64_t t1=now(); for(auto&x:th)x.join();
  uint64_t tot=0; for(uint64_t t=0;t<T;t++)tot+=cnt[t*8]; std::vector<uint32_t> r,q; for(auto&x:R)r.insert(r.end(),x.begin(),x.end()); for(auto&x:W)q.insert(q.end(),x.begin(),x.end());
  printf("ops/s=%.0f bad=%lu session_ckpts=%lu\n",tot/((t1-t0)/1e9),bad.load(),ckpts.load()); pct("read",r); pct("write",q); fflush(stdout); _Exit(bad?1:0);}
static uint64_t p2(uint64_t x){uint64_t p=1;while(p<x)p*=2;return p;}
int main(int c,char**v){ if(c!=11)return 2; std::string dir=v[10]; uint64_t idx=p2(atoll(v[2])/2);
  if(!strcmp(v[1],"faster")){ typedef FasterKv<Key,Value,disk_t> S; S s{typename S::IndexConfig{idx},6442450944ull,dir}; return run(s,v);}
  typedef MemHashIndex<disk_t> H; typedef ColdIndex<disk_t,ColdLogHashIndexDefinition<32>> C; typedef F2Kv<Key,Value,disk_t,H,C> S;
  typename S::HotIndexConfig h{idx}; typename S::ColdIndexConfig ci{1048576,268435456,0.6}; ReadCacheConfig rc{}; rc.enabled=false;
  S s{h,4294967296ull,dir+"/hot_",ci,2147483648ull,dir+"/cold_",0.9,0,rc}; return run(s,v);}
