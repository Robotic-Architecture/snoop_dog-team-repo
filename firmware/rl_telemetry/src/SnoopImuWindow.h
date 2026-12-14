#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace snoop {
// Bounded telemetry-only IMU sample window. It never writes actuators.
class ImuWindow {
public:
    static constexpr size_t capacity=32;
    struct Sample { uint32_t t_us; float acc[3]; float gyro[3]; };
    struct Summary {
        float acc[3]{}; float gyro[3]{};
        uint32_t count=0, newest_age_us=0, span_us=0, max_gap_us=0;
        bool valid=false;
    };
    void clear() { next_=0; used_=0; }
    bool push(uint32_t time, const float* acc, const float* gyro) {
        if (!acc || !gyro) return false;
        for (int i=0;i<3;++i) if (!std::isfinite(acc[i]) || !std::isfinite(gyro[i])) return false;
        if (used_) {
            const Sample& last=samples_[(next_+capacity-1)%capacity];
            // Restart the window after a long acquisition interruption.
            uint32_t delta=time-last.t_us;
            if (!delta) return false;
            if (delta>1000000u) clear();
        }
        Sample& s=samples_[next_];s.t_us=time;
        for (int i=0;i<3;++i) { s.acc[i]=acc[i];s.gyro[i]=gyro[i]; }
        next_=(next_+1)%capacity;if(used_<capacity)++used_;
        return true;
    }
    Summary summarize(uint32_t now, uint32_t window_us=50000u) const {
        Summary r{};
        if (!used_ || !window_us) return r;
        uint32_t last_age=0;
        for (size_t j=0;j<used_;++j) {
            const Sample& s=samples_[(next_+capacity-1-j)%capacity];
            const uint32_t age=now-s.t_us;
            if (age>window_us) break;
            if (!r.count) r.newest_age_us=age;
            else {
                const uint32_t gap=age-last_age;
                if (gap>r.max_gap_us) r.max_gap_us=gap;
            }
            for(int i=0;i<3;++i) { r.acc[i]+=s.acc[i];r.gyro[i]+=s.gyro[i]; }
            last_age=age;++r.count;
        }
        if (!r.count) return r;
        r.span_us=last_age-r.newest_age_us;
        for(int i=0;i<3;++i) { r.acc[i]/=r.count;r.gyro[i]/=r.count; }
        r.valid=r.count>=5 && r.span_us>=30000u && r.newest_age_us<=15000u && r.max_gap_us<=20000u;
        return r;
    }
private:
    Sample samples_[capacity]{};
    size_t next_=0,used_=0;
};
}
