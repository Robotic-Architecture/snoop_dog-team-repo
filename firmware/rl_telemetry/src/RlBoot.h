#pragma once

namespace rl_boot {
inline bool stopMissionForSerial(bool is_boot, bool has_data) {
    return !is_boot && has_data;
}
inline bool runBootStep(int type) {
    return type == 105 || type == 400;
}
inline bool startsStockGait(int forward, int turn) {
    return forward != 0 || turn != 0;
}
}
