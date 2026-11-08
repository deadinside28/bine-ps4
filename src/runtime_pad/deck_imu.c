// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
/* runtime_pad.c part: the Steam Deck's IMU, which the firmware keeps asleep until a HID feature
 * report asks for it (setting 48, SETTING_IMU_MODE, 0x18 = accelerometer and gyroscope). SDL's
 * Steam Deck driver treats SetSensorsEnabled as a no-op and hands out zeros until this is done;
 * the values are then read through SDL (motion.c), in the DualShock 4's frame and units.
 *
 * Found by HID_ID 0003:000028DE:00001205 in sysfs; of its interfaces the one whose 64-byte input
 * reports are type 9 (the ValveInReport header: uint16 version, uint8 type, uint8 length) is the
 * controller's, the others are the keyboard and mouse. No root: if /dev/hidraw* cannot be opened,
 * one clear line says why and motion emulation (pad_motion) is left as the fallback. Re-sent
 * every 5 s and, sooner, while SDL still reports zeros. */
#include "../../gpu/shim/bb_env.h"
#ifdef __linux__
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/hidraw.h>
#include <string.h>
#include <unistd.h>
#include <sys/ioctl.h>

static struct {
    int fd, enabled;
    int scanned, told_missing, told_denied, told_enabled;
    uint64_t last_us;
    char path[320];
} deck_imu={.fd=-1};

/* The controller interface emits 64-byte type-9 reports (buttons, touchpads, IMU) all the time,
 * so it can be told from the keyboard/mouse interfaces before asking for the IMU. */
static int deck_imu_controller_interface(int fd) {
    uint8_t report[64];
    for (int i=0;i<8;++i) {
        const ssize_t n=read(fd,report,sizeof report);
        if (n==(ssize_t)sizeof report && report[2]==0x09 && report[3]==64) return 1;
        usleep(3000);
    }
    return 0;
}
static int deck_imu_send(int fd, uint16_t value) {
    /* HIDIOCSFEATURE's buffer starts with the report number (0), then the 64-byte payload:
     * 0x87 ID_SET_SETTINGS_VALUES, 3-byte header length, setting 48, uint16 value. */
    uint8_t buffer[65]={0};
    buffer[1]=0x87; buffer[2]=3; buffer[3]=48; buffer[4]=(uint8_t)value; buffer[5]=(uint8_t)(value>>8);
    return ioctl(fd,HIDIOCSFEATURE(sizeof buffer),buffer)>=0;
}
static int deck_imu_send_enable(int fd) { return deck_imu_send(fd,0x18); }
static int deck_imu_open(void) {
    DIR *dir=opendir("/sys/class/hidraw");
    if (!dir) return -1;
    int found=-1, denied=0, candidates=0;
    char denied_path[320]="";
    struct dirent *entry;
    while ((entry=readdir(dir))) {
        if (strncmp(entry->d_name,"hidraw",6)) continue;
        char uevent_path[320], uevent[512]={0};
        snprintf(uevent_path,sizeof uevent_path,"/sys/class/hidraw/%s/device/uevent",entry->d_name);
        const int uf=open(uevent_path,O_RDONLY|O_CLOEXEC);
        if (uf<0) continue;
        const ssize_t got=read(uf,uevent,sizeof uevent-1);
        close(uf);
        if (got<=0 || !strstr(uevent,"HID_ID=0003:000028DE:00001205")) continue;
        char path[16+sizeof entry->d_name];
        snprintf(path,sizeof path,"/dev/%s",entry->d_name);
        const int fd=open(path,O_RDWR|O_NONBLOCK|O_CLOEXEC);
        if (fd<0) {
            ++candidates;
            if (errno==EACCES || errno==EPERM) {
                denied=1;
                snprintf(denied_path,sizeof denied_path,"%s",path);
            }
            continue;
        }
        ++candidates;
        if (deck_imu_controller_interface(fd)) {
            found=fd;
            snprintf(deck_imu.path,sizeof deck_imu.path,"%s",path);
            break;
        }
        close(fd);
    }
    closedir(dir);
    if (found>=0) return found;
    if (denied && !deck_imu.told_denied) {
        deck_imu.told_denied=1;
        printf("Deck IMU: %s: permission denied; the Steam Deck's sensors need read/write access "
               "to /dev/hidraw* (input group or a udev rule). Motion emulation is the fallback "
               "with pad_motion=1 unless pad_sensors=1.\n",denied_path);
    } else if (!denied && candidates && !deck_imu.told_missing) {
        deck_imu.told_missing=1;
        printf("Deck IMU: none of the %d hidraw interfaces of 0003:000028DE:00001205 showed a "
               "64-byte type-9 report; the sensors stay asleep (motion emulation: pad_motion=1, "
               "unless pad_sensors=1).\n",candidates);
    }
    return -1;
}
/* Once, at scePadOpen: the scan reads input reports to pick the interface and must not delay a
 * sample in the game loop. */
static void deck_imu_probe(void) {
    if (deck_imu.scanned) return;
    deck_imu.scanned=1;
    deck_imu.fd=deck_imu_open();
}
static void deck_imu_ensure(uint64_t now, int sensors_zero) {
    if (deck_imu.fd<0) {
        if (!deck_imu.scanned) deck_imu_probe();
        return;
    }
    /* Zeros right after the start or after Steam reset the mode: ask again in a second; otherwise
     * once every 5 s, which the firmware accepts while it already streams. */
    if (now-deck_imu.last_us<(sensors_zero ? 1000000u : 5000000u)) return;
    deck_imu.last_us=now;
    if (deck_imu_send_enable(deck_imu.fd)) {
        deck_imu.enabled=1;
        if (!deck_imu.told_enabled) {
            deck_imu.told_enabled=1;
            printf("Deck IMU: sensors on through %s\n",deck_imu.path);
        }
        return;
    }
    static int told;
    if (!told) { told=1; printf("Deck IMU: enabling the sensors failed (%s)\n",strerror(errno)); }
    close(deck_imu.fd);
    deck_imu.fd=-1;
}
/* pad_close and bb-probe --pad-test put the sensor stream back to sleep; a game enables it
 * again when it opens the pad. */
static void deck_imu_disable(void) {
    if (deck_imu.fd>=0) {
        if (deck_imu.enabled) deck_imu_send(deck_imu.fd,0);
        close(deck_imu.fd);
    }
    deck_imu.fd=-1;
    deck_imu.enabled=0;
    deck_imu.scanned=0;
    deck_imu.last_us=0;
    deck_imu.told_missing=deck_imu.told_denied=deck_imu.told_enabled=0;
}
#else
static void deck_imu_probe(void) {}
static void deck_imu_ensure(uint64_t now, int sensors_zero) { (void)now; (void)sensors_zero; }
static void deck_imu_disable(void) {}
#endif
