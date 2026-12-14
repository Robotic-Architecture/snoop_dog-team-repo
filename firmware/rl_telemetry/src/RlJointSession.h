#pragma once

#include <stdint.h>

// Transport-independent validation for an experimental synchronized target
// session. An expired session freezes at the last accepted target; it never
// triggers a new standing posture or releases the servos on its own.
class RlJointSession {
public:
    static constexpr int count = 12;
    static constexpr uint32_t timeout_ms = 250;
    // floor(10.47 rad/s * 0.05 s / (300 deg / 1024)) as in the
    // currently selected checkpoint's simulator; not a measured motor limit.
    static constexpr int max_delta = 102;

    bool begin(uint32_t token, uint32_t now, const int* positions) {
        if (!token || !positions || active_) return false;
        for (int i = 0; i < count; ++i)
            if (positions[i] < 0 || positions[i] > 1023) return false;
        for (int i = 0; i < count; ++i) last_[i] = positions[i];
        token_ = token; sequence_ = 0; timestamp_ = now; active_ = true;
        return true;
    }

    bool accept(uint32_t token, uint32_t seq, uint32_t now, const int* target) {
        if (!target || !active_ || token != token_ || seq != sequence_ || expired(now)) return false;
        for (int i = 0; i < count; ++i) {
            const int delta = target[i] - last_[i];
            if (target[i] < 0 || target[i] > 1023 || delta < -max_delta || delta > max_delta)
                return false;
        }
        for (int i = 0; i < count; ++i) last_[i] = target[i];
        ++sequence_; timestamp_ = now;
        return true;
    }

    bool expired(uint32_t now) const { return active_ && uint32_t(now-timestamp_) >= timeout_ms; }
    bool active() const { return active_; }
    void end() { active_ = false; token_ = 0; }
    uint32_t next() const { return sequence_; }
    int last(int index) const { return last_[index]; }

private:
    int last_[count]{};
    uint32_t token_ = 0, sequence_ = 0, timestamp_ = 0;
    bool active_ = false;
};
