#include "RlJointSession.h"
#include "RlBoot.h"
#include <cassert>
#include <cstdint>

int main() {
    assert(!rl_boot::stopMissionForSerial(true, true));
    assert(rl_boot::stopMissionForSerial(false, true));
    assert(rl_boot::runBootStep(105) && rl_boot::runBootStep(400));
    assert(!rl_boot::runBootStep(101) && !rl_boot::runBootStep(111));
    assert(!rl_boot::startsStockGait(0, 0));
    assert(rl_boot::startsStockGait(1, 0));
    RlJointSession session;
    int start[12], target[12];
    for (int i = 0; i < 12; ++i) start[i] = target[i] = 500;
    assert(!session.begin(0, 100, start));
    assert(session.begin(17, 100, start));
    assert(!session.begin(18, 100, start));
    target[0] = 602;
    assert(!session.accept(18, 0, 101, target));
    assert(!session.accept(17, 1, 101, target));
    target[1] = 603;
    assert(!session.accept(17, 0, 101, target));
    assert(session.next() == 0 && session.last(0) == 500);
    target[1] = 500;
    assert(session.accept(17, 0, 101, target));
    assert(session.next() == 1 && session.last(0) == 602);
    assert(!session.accept(17, 0, 102, target));
    assert(!session.expired(350));
    assert(session.expired(351));
    assert(!session.accept(17, 1, 351, target));
    session.end();
    assert(!session.active());
    assert(session.begin(20, UINT32_MAX-10, start));
    assert(!session.expired(10));
    assert(session.expired(300));
}
