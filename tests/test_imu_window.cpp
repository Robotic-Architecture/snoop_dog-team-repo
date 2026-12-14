#include "SnoopImuWindow.h"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <initializer_list>
int main() {
    snoop::ImuWindow window;
    float a[3]={0,0,9.81f},g[3]={1,2,3};
    assert(!window.summarize(50000).valid);
    for (uint32_t t=5000;t<=50000;t+=5000) assert(window.push(t,a,g));
    auto s=window.summarize(50000);
    assert(s.valid && s.count==10 && s.span_us==45000 && s.max_gap_us==5000);
    assert(std::fabs(s.acc[2]-9.81f)<1e-5 && std::fabs(s.gyro[1]-2)<1e-6);
    assert(!window.push(50000,a,g));
    float bad[3]={0,std::numeric_limits<float>::quiet_NaN(),0};
    assert(!window.push(55000,bad,g));
    assert(!window.summarize(70001).valid);
    window.clear();
    for (uint32_t i=0;i<12;++i) assert(window.push(UINT32_MAX-40000u+i*5000u,a,g));
    assert(window.summarize(14999u).valid); // micros rollover
    window.clear();
    for (uint32_t i=0;i<40;++i) assert(window.push(i*5000u,a,g));
    assert(window.summarize(195000u).valid);
    window.clear();
    for (uint32_t t: {0u,5000u,10000u,35000u,40000u,45000u}) assert(window.push(t,a,g));
    assert(!window.summarize(45000u).valid); // 25-ms internal gap
}
