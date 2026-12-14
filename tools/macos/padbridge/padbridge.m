// padbridge: reads the pads through Apple's GameController framework and
// keeps their state in a small mapped file that Mangrove's GameInput reads
// (MANGROVE_PAD_BRIDGE, crates/mangrove-hle/src/modules/gameinput_bridge.rs,
// which documents the layout). tools/macos/mangrove.sh builds and starts it.
//
//   padbridge FILE [--watch-pid PID] [--dump SECONDS]
//
// --watch-pid: ends when that process is gone (the launcher execs Wine, so
// its PID is the game's launcher). --dump: prints each change of the pads
// for SECONDS, then ends (a native check that the pads are read).
// On its way out it clears the slots and the heartbeat, so a pad never stays
// held at its last state.
#import <Foundation/Foundation.h>
#import <GameController/GameController.h>

#include <fcntl.h>
#include <math.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/time.h>
#include <unistd.h>

enum {
    PADS = 4,
    SIZE = 128,
    SLOTS_AT = 24,
    SLOT_SIZE = 20,
    HASH_AT = SLOTS_AT + PADS * SLOT_SIZE,
};
static const uint32_t MAGIC = 0x3142504d; // "MPB1" little-endian
static const uint32_t VERSION = 1;

typedef struct {
    uint32_t flags;
    uint16_t buttons;
    uint8_t left_trigger, right_trigger;
    int16_t left_x, left_y, right_x, right_y;
    uint32_t changes;
} Slot;
_Static_assert(sizeof(Slot) == SLOT_SIZE, "slot layout");

static uint8_t *block;
static uint64_t seq;
static Slot slots[PADS];
static __strong GCController *owners[PADS];
static uint64_t last_written_ms;
static int dumping;

static uint64_t now_ms(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (uint64_t)tv.tv_sec * 1000 + (uint64_t)tv.tv_usec / 1000;
}

static uint64_t fnv1a(const uint8_t *b, size_t n) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 0x00000100000001b3ULL;
    return h;
}

// Odd sequence, the body, even sequence, then the hash over all of it: a
// reader that catches any step in between sees an odd sequence or a hash
// that does not match, and reads again.
static void publish(uint64_t beat) {
    seq++;
    atomic_store_explicit((_Atomic uint64_t *)(block + 8), seq, memory_order_release);
    atomic_thread_fence(memory_order_release);
    memcpy(block + 16, &beat, 8);
    memcpy(block + SLOTS_AT, slots, sizeof(slots));
    atomic_thread_fence(memory_order_release);
    seq++;
    atomic_store_explicit((_Atomic uint64_t *)(block + 8), seq, memory_order_release);
    uint64_t hash = fnv1a(block + 8, HASH_AT - 8);
    atomic_thread_fence(memory_order_release);
    memcpy(block + HASH_AT, &hash, 8);
}

static int16_t axis(float v) {
    if (!(v == v)) return 0; // NaN
    if (v > 1) v = 1;
    if (v < -1) v = -1;
    long r = v >= 0 ? lroundf(v * 32767.0f) : lroundf(v * 32768.0f);
    if (r > 32767) r = 32767;
    if (r < -32768) r = -32768;
    return (int16_t)r;
}

static uint8_t trigger(float v) {
    if (!(v == v) || v <= 0) return 0;
    if (v >= 1) return 255;
    return (uint8_t)lroundf(v * 255.0f);
}

// A pad in XInput's terms (wButtons bits, triggers 0-255, sticks up positive).
static Slot read_pad(GCController *c, const Slot *was) {
    Slot s = {0};
    GCExtendedGamepad *g = c.extendedGamepad;
    if (!g) return s;
    s.flags = 1;
    uint16_t b = 0;
    if (g.dpad.up.isPressed) b |= 0x0001;
    if (g.dpad.down.isPressed) b |= 0x0002;
    if (g.dpad.left.isPressed) b |= 0x0004;
    if (g.dpad.right.isPressed) b |= 0x0008;
    if (g.buttonMenu.isPressed) b |= 0x0010;
    if (g.buttonOptions && g.buttonOptions.isPressed) b |= 0x0020;
    if (g.leftThumbstickButton && g.leftThumbstickButton.isPressed) b |= 0x0040;
    if (g.rightThumbstickButton && g.rightThumbstickButton.isPressed) b |= 0x0080;
    if (g.leftShoulder.isPressed) b |= 0x0100;
    if (g.rightShoulder.isPressed) b |= 0x0200;
    if (g.buttonA.isPressed) b |= 0x1000;
    if (g.buttonB.isPressed) b |= 0x2000;
    if (g.buttonX.isPressed) b |= 0x4000;
    if (g.buttonY.isPressed) b |= 0x8000;
    s.buttons = b;
    s.left_trigger = trigger(g.leftTrigger.value);
    s.right_trigger = trigger(g.rightTrigger.value);
    s.left_x = axis(g.leftThumbstick.xAxis.value);
    s.left_y = axis(g.leftThumbstick.yAxis.value);
    s.right_x = axis(g.rightThumbstick.xAxis.value);
    s.right_y = axis(g.rightThumbstick.yAxis.value);
    s.changes = was->changes;
    return s;
}

static int same(const Slot *a, const Slot *b) {
    return a->flags == b->flags && a->buttons == b->buttons && a->left_trigger == b->left_trigger &&
           a->right_trigger == b->right_trigger && a->left_x == b->left_x && a->left_y == b->left_y &&
           a->right_x == b->right_x && a->right_y == b->right_y;
}

static void attach(GCController *c) {
    for (int i = 0; i < PADS; i++)
        if (owners[i] == c) return;
    for (int i = 0; i < PADS; i++) {
        if (!owners[i]) {
            owners[i] = c;
            fprintf(stderr, "padbridge: slot %d: %s (%s)\n", i, c.vendorName.UTF8String ?: "pad",
                    c.extendedGamepad ? "extended gamepad" : "no extended gamepad profile: not read");
            return;
        }
    }
}

static void detach(GCController *c) {
    for (int i = 0; i < PADS; i++) {
        if (owners[i] == c) {
            owners[i] = nil;
            fprintf(stderr, "padbridge: slot %d: gone\n", i);
        }
    }
}

static void tick(void) {
    int changed = 0;
    for (int i = 0; i < PADS; i++) {
        Slot now = owners[i] ? read_pad(owners[i], &slots[i]) : (Slot){0};
        if (!same(&now, &slots[i])) {
            now.changes = slots[i].changes + 1;
            slots[i] = now;
            changed = 1;
            if (dumping)
                printf("%llu slot %d: on=%u buttons=%04x lt=%u rt=%u l=(%d,%d) r=(%d,%d)\n",
                       (unsigned long long)now_ms(), i, now.flags, now.buttons, now.left_trigger,
                       now.right_trigger, now.left_x, now.left_y, now.right_x, now.right_y);
        }
    }
    uint64_t t = now_ms();
    if (changed || t - last_written_ms >= 100) {
        last_written_ms = t;
        publish(t);
    }
}

static void leave(int code) {
    memset(slots, 0, sizeof(slots));
    publish(0);
    msync(block, SIZE, MS_SYNC);
    fflush(stdout);
    exit(code);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 2) {
            fprintf(stderr, "usage: padbridge FILE [--watch-pid PID] [--dump SECONDS]\n");
            return 2;
        }
        const char *path = argv[1];
        pid_t watch = 0;
        double dump_s = 0;
        for (int i = 2; i + 1 < argc; i += 2) {
            if (!strcmp(argv[i], "--watch-pid")) watch = (pid_t)atoi(argv[i + 1]);
            else if (!strcmp(argv[i], "--dump")) dump_s = atof(argv[i + 1]);
        }
        dumping = dump_s > 0;
        int fd = open(path, O_RDWR | O_CREAT, 0644);
        if (fd < 0 || ftruncate(fd, SIZE) != 0) {
            perror("padbridge: open");
            return 3;
        }
        block = mmap(NULL, SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (block == MAP_FAILED) {
            perror("padbridge: mmap");
            return 3;
        }
        memset(block, 0, SIZE);
        memcpy(block, &MAGIC, 4);
        memcpy(block + 4, &VERSION, 4);
        publish(now_ms());

        // The game's window has the focus, not this process: without this
        // GameController sends a background process no input.
        if (@available(macOS 11.3, *)) GCController.shouldMonitorBackgroundEvents = YES;

        NSNotificationCenter *nc = NSNotificationCenter.defaultCenter;
        [nc addObserverForName:GCControllerDidConnectNotification
                        object:nil
                         queue:NSOperationQueue.mainQueue
                    usingBlock:^(NSNotification *n) { attach(n.object); }];
        [nc addObserverForName:GCControllerDidDisconnectNotification
                        object:nil
                         queue:NSOperationQueue.mainQueue
                    usingBlock:^(NSNotification *n) { detach(n.object); }];
        for (GCController *c in GCController.controllers) attach(c);

        dispatch_source_t timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, dispatch_get_main_queue());
        dispatch_source_set_timer(timer, DISPATCH_TIME_NOW, 4 * NSEC_PER_MSEC, 1 * NSEC_PER_MSEC);
        dispatch_source_set_event_handler(timer, ^{ tick(); });
        dispatch_resume(timer);

        dispatch_source_t watcher = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, dispatch_get_main_queue());
        dispatch_source_set_timer(watcher, DISPATCH_TIME_NOW, 500 * NSEC_PER_MSEC, 50 * NSEC_PER_MSEC);
        uint64_t until = dumping ? now_ms() + (uint64_t)(dump_s * 1000) : 0;
        dispatch_source_set_event_handler(watcher, ^{
            if (watch && kill(watch, 0) != 0) {
                fprintf(stderr, "padbridge: process %d is gone; ending\n", watch);
                leave(0);
            }
            if (until && now_ms() >= until) {
                int n = 0;
                for (int i = 0; i < PADS; i++) n += owners[i] != nil;
                printf("padbridge: %d pad(s); end of dump\n", n);
                leave(0);
            }
        });
        dispatch_resume(watcher);

        static dispatch_source_t sigs[3];
        int nums[3] = {SIGTERM, SIGINT, SIGHUP};
        for (int i = 0; i < 3; i++) {
            signal(nums[i], SIG_IGN);
            sigs[i] = dispatch_source_create(DISPATCH_SOURCE_TYPE_SIGNAL, (uintptr_t)nums[i], 0, dispatch_get_main_queue());
            dispatch_source_set_event_handler(sigs[i], ^{ leave(0); });
            dispatch_resume(sigs[i]);
        }
        fprintf(stderr, "padbridge: writing %s\n", path);
        // The main run loop serves the main queue and NSOperationQueue.mainQueue,
        // where GameController posts its notifications and waits for them;
        // dispatch_main() parks the main thread and GameController stood still.
        CFRunLoopRun();
        leave(0);
    }
}
