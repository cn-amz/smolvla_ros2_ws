#pragma once
// Opt-in bounded in-memory diagnostics. No writes on the callback hot path.
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>
#include <unistd.h>
#include <sys/syscall.h>
namespace smolvla_observation_relay {
class FlowTrace {
 public:
  struct Event { const char *stage; long long start, end, cpu, source, observed; long tid; };
  FlowTrace() { const auto p=std::getenv("SMOLVLA_TRACE_DIR"); if(p) folder_=p; }
  bool enabled() const { return !folder_.empty(); }
  static long long now() {return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();}
  static long long cpu() {timespec t{}; clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);return t.tv_sec*1000000000LL+t.tv_nsec;}
  void add(Event e) {if(!enabled())return;std::lock_guard<std::mutex> lock(mutex_);if(events_.size()<100000)events_.push_back(e);else ++dropped_;}
  ~FlowTrace() noexcept {
    if(!enabled())return;
    try {
      std::filesystem::create_directories(folder_);
      std::ofstream f(folder_+"/relay-"+std::to_string(getpid())+".jsonl");
      f<<"{\"kind\":\"metadata\",\"pid\":"<<getpid()<<",\"dropped\":"<<dropped_<<"}\n";
      for(const auto &e:events_)f<<"{\"stage\":\""<<e.stage<<"\",\"start_ns\":"<<e.start<<",\"end_ns\":"<<e.end<<",\"cpu_ns\":"<<e.cpu<<",\"source_ros_ns\":"<<e.source<<",\"observed_ns\":"<<e.observed<<",\"tid\":"<<e.tid<<"}\n";
    } catch(...) {} // Diagnostics must not change relay shutdown semantics.
  }
 private:
  std::string folder_;std::mutex mutex_;std::vector<Event> events_;unsigned long dropped_=0;
};
class FlowSpan {
 public:
  FlowSpan(FlowTrace &trace,const char *stage,long long source=0,long long observed=0):trace_(trace),event_{stage,0,0,0,source,observed,0} {
    if(trace_.enabled()){event_.start=FlowTrace::now();cpu_=FlowTrace::cpu();event_.tid=syscall(SYS_gettid);}
  }
  ~FlowSpan(){if(trace_.enabled()){event_.end=FlowTrace::now();event_.cpu=FlowTrace::cpu()-cpu_;trace_.add(event_);}}
 private:FlowTrace &trace_;FlowTrace::Event event_;long long cpu_=0;
};
}
