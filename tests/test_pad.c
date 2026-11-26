// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#define _GNU_SOURCE
#include <assert.h>
#include <unistd.h>
#include "../src/runtime_pad.c"

static int capture;
static int stub_overlay_captures_input(void) { return capture; }
static void stub_mouse_take(double *dx, double *dy, int *up, int *down) { *dx=*dy=0; *up=*down=0; }
static int stub_mouse_captured(void) { return 0; }
static void stub_mouse_look_enable(int enabled) { (void)enabled; }
static void stub_mouse_capture(void) {}
static int stub_camera_look(float yaw, float pitch) { (void)yaw; (void)pitch; return 0; }
static void stub_filter_pad(uint32_t *buttons, const uint8_t *sticks) { (void)buttons; (void)sticks; }
static int stub_pointer_wanted(void) { return 0; }
/* The game's image is not mapped here: the mouse's auto-rotation hold leaves its code alone. */
int runtime_memory_low_info(uintptr_t address, int *prot, uintptr_t *end) { (void)address; (void)prot; (void)end; return 0; }
static int stub_video_active(void) { return 0; }
static int stub_world_active(void) { return 1; }
static uint64_t stub_world_us(void) { return 0; }
static int stub_video_skip(void) { return 0; }
static int stub_free_camera(void) { return 0; }
const BineGpuHostApi *BineGetGpuHostApi(void) {
    static const BineGpuHostApi api = {
        .struct_size = (uint32_t)sizeof(BineGpuHostApi),
        .abi_version = BINE_FRONTEND_ABI_VERSION,
        .overlay_captures_input = stub_overlay_captures_input,
        .mouse_take = stub_mouse_take,
        .mouse_captured = stub_mouse_captured,
        .mouse_look_enable = stub_mouse_look_enable,
        .mouse_capture = stub_mouse_capture,
        .camera_look = stub_camera_look,
        .filter_pad = stub_filter_pad,
        .pointer_wanted = stub_pointer_wanted,
        .video_active = stub_video_active,
        .world_active = stub_world_active,
        .world_us = stub_world_us,
        .video_skip = stub_video_skip,
        .free_camera = stub_free_camera,
    };
    return &api;
}
void runtime_re_watch_tick(const void *pad_buffer, uint64_t reads) { (void)pad_buffer; (void)reads; }
uintptr_t runtime_libc_base;
uintptr_t runtime_lookup(const RuntimeExport *table, size_t count, const char *name) {
    (void)table; (void)count; (void)name;
    return 0;
}

static void inject(const char *path, const char *tokens) {
    FILE *f=fopen(path,"w");
    assert(f);
    fputs(tokens,f);
    fclose(f);
    usleep(25000);
}

static void assert_near(float got, float want) { assert(fabsf(got-want)<1e-3f); }

int main(void) {
    unsetenv("BB_PAD_TOUCH_SPLIT"); unsetenv("BB_PAD_SENSORS"); unsetenv("BB_PAD_MOTION");
    /* The two touchpads as the DS4's panel: edges and the mode from the env. */
    uint16_t tx=0, ty=0;
    assert(touch_split_mode(1)==TOUCH_SPLIT_FULL && touch_split_mode(2)==TOUCH_SPLIT_HALF);
    touch_split_point(0,0.0f,0.0f,TOUCH_SPLIT_HALF,&tx,&ty);
    assert(tx==0 && ty==0);
    touch_split_point(0,1.0f,1.0f,TOUCH_SPLIT_HALF,&tx,&ty);
    assert(tx==959 && ty==942);
    touch_split_point(1,0.0f,0.5f,TOUCH_SPLIT_HALF,&tx,&ty);
    assert(tx==960 && ty==471);
    touch_split_point(1,1.0f,0.5f,TOUCH_SPLIT_HALF,&tx,&ty);
    assert(tx==1919);
    touch_split_point(1,1.0f,1.0f,TOUCH_SPLIT_FULL,&tx,&ty);
    assert(tx==1919 && ty==942);
    touch_split_point(0,0.25f,0.5f,TOUCH_SPLIT_FULL,&tx,&ty);
    assert(tx==480 && ty==471);
    setenv("BB_PAD_TOUCH_SPLIT","full",1);
    assert(touch_split_mode(2)==TOUCH_SPLIT_FULL);
    setenv("BB_PAD_TOUCH_SPLIT","half",1);
    assert(touch_split_mode(1)==TOUCH_SPLIT_HALF);
    setenv("BB_PAD_TOUCH_SPLIT","auto",1);
    assert(touch_split_mode(2)==TOUCH_SPLIT_HALF && touch_split_mode(1)==TOUCH_SPLIT_FULL);
    unsetenv("BB_PAD_TOUCH_SPLIT");
    /* Sensor maths: a 1 rad/s turn about Y for a second, and the tilt correction. */
    {
        float q[4]={0,0,0,1}, gyro[3]={0,1,0};
        for (int i=0;i<1000;++i) imu_quat_integrate(q,gyro,0.001f);
        assert_near(q[1],sinf(0.5f)); assert_near(q[3],cosf(0.5f));
        float up[3], accel[3]={0,1,0};
        imu_up_in_frame(q,up);
        assert_near(up[1],1.0f);
        q[0]=0; q[1]=0; q[2]=sinf(0.785398f); q[3]=cosf(0.785398f); /* rolled 90 degrees */
        imu_up_in_frame(q,up); assert_near(up[0],1.0f);
        for (int i=0;i<1000;++i) imu_tilt_correct(q,accel,1.0f-expf(-0.016f/0.5f));
        imu_up_in_frame(q,up); assert_near(up[0],0.0f); assert_near(up[1],1.0f);
        const float side[3]={1,0,0}, down[3]={0,-1,0};
        imu_quat_from_up(side,q); imu_up_in_frame(q,up); assert_near(up[0],1.0f);
        imu_quat_from_up(down,q); imu_up_in_frame(q,up); assert_near(up[1],-1.0f);
        q[0]=q[1]=q[2]=0.0f; q[3]=1.0f; /* exactly upside down must stay finite */
        imu_tilt_correct(q,down,1.0f); imu_up_in_frame(q,up); assert_near(up[1],-1.0f);
    }

    char path[]="/tmp/bbport-pad-test-XXXXXX";
    int fd=mkstemp(path);
    assert(fd>=0);
    close(fd);
    setenv("BB_PAD_FILE",path,1);
    /* bbport.ini controls: buttons moved, a trigger as a button and a button as a trigger. */
    char config[]="/tmp/bbport-pad-config-XXXXXX";
    int config_fd=mkstemp(config);
    assert(config_fd>=0);
    const char controls[]="upscaler=fsr3\npad.cross=b\npad.circle=a\npad.r2=rightshoulder\n"
                          "pad.r1=righttrigger\nkey.cross=X, Space\npad.touchpad_right=misc2\n"
                          "pad.bogus=a\nkey.l3=Left Ctrl+C, Keypad +\n";
    assert(write(config_fd,controls,sizeof(controls)-1)==(ssize_t)(sizeof(controls)-1));
    close(config_fd);
    setenv("BB_CONFIG",config,1);
    setenv("SDL_VIDEODRIVER","dummy",1);
    /* Only the virtual test controller is a gamepad, whatever is plugged in. */
    SDL_SetHint(SDL_HINT_GAMECONTROLLER_IGNORE_DEVICES_EXCEPT,"0x1d50/0x6189");
    assert(SDL_Init(SDL_INIT_VIDEO|SDL_INIT_GAMEPAD));
    /* The keyboard defaults: Escape the menu, R2 a Shift chord on the left button. */
    bind_defaults();
    assert(bindings[IN_OPTIONS].keys[0]==SDL_SCANCODE_ESCAPE && bindings[IN_OPTIONS].mods[0]<0);
    assert(bindings[IN_R2].keys[0]==MOUSE_KEY+SDL_BUTTON_LEFT && bindings[IN_R2].mods[0]==SDL_SCANCODE_LSHIFT);
    assert(bindings[IN_R1].keys[0]==MOUSE_KEY+SDL_BUTTON_LEFT && bindings[IN_R1].mods[0]<0);
    /* A chord on the keyboard: C alone is R3, Ctrl+C is L3 and not R3 too. */
    load_bindings();
    assert(bindings[IN_L3].key_count==2 && bindings[IN_L3].keys[0]==SDL_SCANCODE_C &&
           bindings[IN_L3].mods[0]==SDL_SCANCODE_LCTRL && bindings[IN_L3].keys[1]==SDL_SCANCODE_KP_PLUS &&
           bindings[IN_L3].mods[1]<0);
    {
        bool keys[SDL_SCANCODE_COUNT]={0};
        keys[SDL_SCANCODE_C]=true;
        assert(key_down(keys,IN_R3) && !key_down(keys,IN_L3));
        keys[SDL_SCANCODE_LCTRL]=true;
        assert(key_down(keys,IN_L3) && !key_down(keys,IN_R3));
    }
    assert(pad_init()==0 && pad_open(1,0,0,NULL)==1);
    PadData data;
    inject(path,"cross l3 touchpad_left");
    assert(pad_read_state(1,&data)==0);
    assert((data.buttons & (BTN_CROSS|BTN_L3|BTN_TOUCHPAD))==(BTN_CROSS|BTN_L3|BTN_TOUCHPAD));
    /* A new touch gets a new id (1..127), as from a DualShock 4: the game ignores id 0. */
    assert(data.touch_count==1 && data.touches[0].x==480 && data.touches[0].y==471 && data.touches[0].id==1);
    inject(path,"touchpad_right");
    assert(pad_read_state(1,&data)==0 && data.touch_count==1 && data.touches[0].x==1440);
    inject(path,"");
    assert(pad_read_state(1,&data)==0 && data.buttons==0 && data.touch_count==0);
    /* The press that closes the text dialog stays out of the game until it is released; the next
     * press reaches it. */
    capture=1;
    inject(path,"cross");
    assert(pad_read_state(1,&data)==0 && data.buttons==0);
    capture=0;
    assert(pad_read_state(1,&data)==0 && !(data.buttons & BTN_CROSS));
    inject(path,"");
    assert(pad_read_state(1,&data)==0 && data.buttons==0);
    inject(path,"cross");
    assert(pad_read_state(1,&data)==0 && (data.buttons & BTN_CROSS));
    inject(path,"");
    assert(pad_read_state(1,&data)==0 && data.buttons==0);

    SDL_VirtualJoystickTouchpadDesc touch[2]={{.nfingers=2},{.nfingers=2}};
    SDL_VirtualJoystickSensorDesc sensor[2]={{SDL_SENSOR_ACCEL,250.0f},{SDL_SENSOR_GYRO,250.0f}};
    SDL_VirtualJoystickDesc desc;
    SDL_INIT_INTERFACE(&desc);
    desc.type=SDL_JOYSTICK_TYPE_GAMEPAD;
    desc.naxes=SDL_GAMEPAD_AXIS_COUNT;
    desc.nbuttons=SDL_GAMEPAD_BUTTON_COUNT;
    desc.button_mask=(1u<<SDL_GAMEPAD_BUTTON_COUNT)-1;
    desc.axis_mask=(1u<<SDL_GAMEPAD_AXIS_COUNT)-1;
    desc.name="bbport test controller";
    desc.vendor_id=0x1d50;
    desc.product_id=0x6189;
    desc.ntouchpads=2; /* the Steam Deck's two trackpads */
    desc.touchpads=touch;
    desc.nsensors=2;
    desc.sensors=sensor;
    SDL_JoystickID id=SDL_AttachVirtualJoystick(&desc);
    assert(id!=0);
    SDL_Joystick *joystick=SDL_OpenJoystick(id);
    assert(joystick);
    /* The real-sensor path (the first read enables the sensors, so the data is sent after it):
     * flat and still, then a turn about Y (the DS4's units come out). */
    const float flat[3]={0.0f,9.80665f,0.0f}, still[3]={0.0f,0.0f,0.0f}, spin[3]={0.0f,1.0f,0.0f};
    /* Left and right touchpads as the two halves of the DS4 panel. */
    assert(SDL_SetJoystickVirtualTouchpad(joystick,0,0,true,0.75f,0.5f,1.0f));
    assert(SDL_SetJoystickVirtualTouchpad(joystick,1,0,true,0.25f,1.0f,1.0f));
    assert(SDL_SetJoystickVirtualButton(joystick,SDL_GAMEPAD_BUTTON_TOUCHPAD,true));
    SDL_UpdateJoysticks();
    SDL_UpdateGamepads();
    assert(pad_read_state(1,&data)==0);
    assert(gamepad && data.touch_count==2 && (data.buttons & BTN_TOUCHPAD));
    assert(data.touches[0].x==719 && data.touches[0].y==471 && data.touches[0].id==2);
    assert(data.touches[1].x==1200 && data.touches[1].y==942 && data.touches[1].id==3);
    /* Flat and still: 1 g up, no turn, the identity orientation, in the DS4's units. */
    assert(SDL_SendJoystickVirtualSensorData(joystick,SDL_SENSOR_ACCEL,SDL_GetTicksNS(),flat,3));
    assert(SDL_SendJoystickVirtualSensorData(joystick,SDL_SENSOR_GYRO,SDL_GetTicksNS(),still,3));
    SDL_UpdateJoysticks();
    SDL_UpdateGamepads();
    assert(pad_read_state(1,&data)==0);
    assert(fabsf(data.acceleration[1]-1.0f)<0.05f && fabsf(data.acceleration[0])<0.05f);
    assert(fabsf(data.angular_velocity[1])<0.01f && fabsf(data.orientation[3])>0.99f);
    capture=1;
    assert(pad_read_state(1,&data)==0 && data.touch_count==0 && data.buttons==0);
    capture=0;
    assert(SDL_SetJoystickVirtualTouchpad(joystick,0,0,false,0,0,0));
    assert(SDL_SetJoystickVirtualTouchpad(joystick,1,0,false,0,0,0));
    SDL_UpdateJoysticks();
    SDL_UpdateGamepads();
    assert(pad_read_state(1,&data)==0 && data.touch_count==1 && data.touches[0].x==480);
    /* The right trackpad's click (MISC2 on the Steam Deck) is the touchpad button too. */
    assert(SDL_SetJoystickVirtualButton(joystick,SDL_GAMEPAD_BUTTON_TOUCHPAD,false));
    SDL_UpdateJoysticks();
    SDL_UpdateGamepads();
    assert(pad_read_state(1,&data)==0 && !(data.buttons & BTN_TOUCHPAD));
    assert(SDL_SetJoystickVirtualButton(joystick,SDL_GAMEPAD_BUTTON_MISC2,true));
    SDL_UpdateJoysticks();
    SDL_UpdateGamepads();
    assert(pad_read_state(1,&data)==0 && (data.buttons & BTN_TOUCHPAD) &&
           data.touch_count==1 && data.touches[0].x==1440);
    assert(SDL_SetJoystickVirtualButton(joystick,SDL_GAMEPAD_BUTTON_MISC2,false));
    assert(SDL_SetJoystickVirtualButton(joystick,SDL_GAMEPAD_BUTTON_EAST,true));
    assert(SDL_SetJoystickVirtualButton(joystick,SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER,true));
    assert(SDL_SetJoystickVirtualAxis(joystick,SDL_GAMEPAD_AXIS_RIGHT_TRIGGER,32767));
    SDL_UpdateJoysticks();
    SDL_UpdateGamepads();
    assert(pad_read_state(1,&data)==0);
    assert(data.buttons==(BTN_CROSS|BTN_R2|BTN_R1) && data.r2==255);
    assert(bindings[IN_CROSS].key_count==2 && bindings[IN_CROSS].keys[0]==SDL_SCANCODE_X &&
           bindings[IN_CROSS].keys[1]==SDL_SCANCODE_SPACE);
    /* A turn about Y reaches the orientation; ResetOrientation puts it back from the gravity. */
    assert(SDL_SendJoystickVirtualSensorData(joystick,SDL_SENSOR_GYRO,SDL_GetTicksNS(),spin,3));
    SDL_UpdateJoysticks();
    SDL_UpdateGamepads();
    SDL_Delay(40);
    assert(pad_read_state(1,&data)==0);
    assert(data.angular_velocity[1]>0.5f && fabsf(data.orientation[1])>0.001f &&
           fabsf(data.acceleration[1]-1.0f)<0.05f);
    /* Reset on its side: the orientation comes from gravity again (a 90-degree roll about Z). */
    const float side[3]={9.80665f,0.0f,0.0f};
    assert(SDL_SendJoystickVirtualSensorData(joystick,SDL_SENSOR_ACCEL,SDL_GetTicksNS(),side,3));
    SDL_UpdateJoysticks();
    SDL_UpdateGamepads();
    assert(pad_reset_orientation(1)==0);
    assert(pad_read_state(1,&data)==0 && fabsf(data.acceleration[0]-1.0f)<0.05f &&
           fabsf(data.orientation[2])>0.6f);
    assert(pad_reset_orientation(1)==0);
    assert(SDL_SendJoystickVirtualSensorData(joystick,SDL_SENSOR_ACCEL,SDL_GetTicksNS(),flat,3));
    assert(SDL_SendJoystickVirtualSensorData(joystick,SDL_SENSOR_GYRO,SDL_GetTicksNS(),still,3));
    SDL_UpdateJoysticks();
    SDL_UpdateGamepads();
    assert(pad_read_state(1,&data)==0 && fabsf(data.orientation[3])>0.99f);
    /* scePadSetMotionSensorState(0): zeros; (1): the sensors again. */
    assert(pad_set_motion_state(1,0)==0);
    assert(pad_read_state(1,&data)==0 && data.orientation[3]==0.0f &&
           data.acceleration[1]==0.0f && data.angular_velocity[1]==0.0f);
    assert(pad_set_motion_state(1,1)==0);
    assert(SDL_SendJoystickVirtualSensorData(joystick,SDL_SENSOR_ACCEL,SDL_GetTicksNS(),flat,3));
    SDL_UpdateJoysticks();
    SDL_UpdateGamepads();
    assert(pad_read_state(1,&data)==0 && fabsf(data.acceleration[1]-1.0f)<0.05f);
    /* The angular velocity deadband, on and off around 0.01 rad/s. */
    const float small[3]={0.0f,0.01f,0.0f};
    assert(SDL_SendJoystickVirtualSensorData(joystick,SDL_SENSOR_GYRO,SDL_GetTicksNS(),small,3));
    SDL_UpdateJoysticks();
    SDL_UpdateGamepads();
    assert(pad_set_angular_deadband(1,1)==0);
    assert(pad_read_state(1,&data)==0 && data.angular_velocity[1]==0.0f);
    assert(pad_set_angular_deadband(1,0)==0);
    assert(pad_read_state(1,&data)==0 && fabsf(data.angular_velocity[1]-0.01f)<1e-4f);
    /* A right click under a finger already on the right trackpad: one touch, not a second. */
    assert(SDL_SetJoystickVirtualTouchpad(joystick,1,0,true,0.25f,0.5f,1.0f));
    assert(SDL_SetJoystickVirtualButton(joystick,SDL_GAMEPAD_BUTTON_MISC2,true));
    SDL_UpdateJoysticks();
    SDL_UpdateGamepads();
    assert(pad_read_state(1,&data)==0 && (data.buttons & BTN_TOUCHPAD) && data.touch_count==1 &&
           data.touches[0].x==1200);
    assert(SDL_SetJoystickVirtualButton(joystick,SDL_GAMEPAD_BUTTON_MISC2,false));
    assert(SDL_SetJoystickVirtualTouchpad(joystick,1,0,false,0,0,0));
    SDL_UpdateJoysticks();
    SDL_UpdateGamepads();
    SDL_CloseJoystick(joystick);
    if (gamepad) SDL_CloseGamepad(gamepad);
    gamepad=NULL;
    assert(SDL_DetachVirtualJoystick(id));
    SDL_Quit();
    unlink(path);
    unlink(config);
    /* The round dead zone: inside it the centre; along one axis as the per-axis one; a push close
     * to an axis keeps its small part of the other one (per axis it was dropped). */
    {
        const int dz=pad_deadzone, outer=pad_deadzone_outer;
        pad_deadzone=10; pad_deadzone_outer=127;
        uint8_t x=0, y=0;
        stick_round(6,6,&x,&y); assert(x==128 && y==128);       /* length 8.5: inside */
        stick_round(0,-9,&x,&y); assert(x==128 && y==128);
        stick_round(127,0,&x,&y); assert(x==255 && y==128);     /* full: full */
        stick_round(-128,0,&x,&y); assert(x==0 && y==128);
        stick_round(0,40,&x,&y); assert(x==128 && y==161);      /* 128 + 128*30/117 */
        stick_round(8,100,&x,&y);                               /* per axis: x 128 */
        assert(x>=133 && x<=136 && y>=225 && y<=228);
        stick_round(127,127,&x,&y); assert(x==255 && y==255);   /* a square gate's corner */
        pad_deadzone=dz; pad_deadzone_outer=outer;
    }
    /* Mouse: names, the look stick's speed-to-deflection at two frame rates, the wheel's presses. */
    assert(key_from_name("Mouse Left")==MOUSE_KEY+SDL_BUTTON_LEFT && key_from_name("wheel down")==MOUSE_WHEEL_DOWN);
    for (int rate=60;rate<=240;rate*=4) {
        PadData m; memset(&m,0,sizeof m);
        look_x=look_y=0; look_last_us=1;
        const uint64_t step=1000000/rate;
        for (int i=1;i<=rate;++i) { /* 500 pixels/s to the right for a second */
            m.right_x=m.right_y=128;
            apply_mouse_look(&m,500.0/rate,0,1+i*step,1);
        }
        assert(m.right_x>=128+16+50 && m.right_x<=128+16+62 && m.right_y==128);
        m.right_x=128;
        apply_mouse_look(&m,0,0,1+(rate+60)*step,1); /* still: back to the pad's stick */
        for (int i=0;i<20;++i) apply_mouse_look(&m,0,0,1+(rate+61+i)*step,1);
        assert(m.right_x==128);
    }
    mouse_wheel_step(1000000,0,2);
    assert(wheel_phase[1]==1 && mouse_key_down(MOUSE_WHEEL_DOWN));
    mouse_wheel_step(1070000,0,0);
    assert(!mouse_key_down(MOUSE_WHEEL_DOWN));
    mouse_wheel_step(1140000,0,0);
    assert(mouse_key_down(MOUSE_WHEEL_DOWN) && wheel_pending[1]==0);
    puts("PASS: pad ABI, debug camera chord, left/right clicks, SDL touch coordinates, overlay capture, controls, mouse");
}
