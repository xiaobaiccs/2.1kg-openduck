#!/usr/bin/env bash
# Open Duck Mini V2 · Raspberry Pi Zero 2W 一键部署与底层除雷脚本
# 适用于 Raspberry Pi OS Lite (64-bit) Bookworm / Trixie
#
# 一键完成：
#   1. 启用软件 I2C (/dev/i2c-3, i2c-gpio on GPIO2/3) 并关闭易与 BNO055 死锁的硬件 i2c_arm（显式置于 [all] 段）
#   2. 禁用 HDMI 音频抢占 (vc4-kms-v3d,noaudio) + 配置 MAX98357A I2S (hifiberry-dac) 与按声卡名绑定的 /etc/asound.conf
#   3. 安装微雪 WCH CH343 (ttyACM*) + FTDI (ttyUSB*) udev 规则：固定 /dev/ttyServo + 0666 + 禁 ModemManager 抢占
#   4. 锁定 CPU performance 1GHz 满频防 50Hz ONNX 抖动 + 装齐 dnsmasq-base 保户外热点一次点亮
#   5. 创建共享系统 GPIO 的精简虚拟环境 ~/duck-env（剔除 openai / pypot / pygame，彻底杜绝 512MB RAM 编译 OOM）
#
# 用法：
#   sudo bash deploy/setup_pi.sh

set -euo pipefail

if [ "${EUID:-$(id -u)}" -ne 0 ]; then
  echo "[错误] 请使用 sudo 运行：sudo bash $0"
  exit 1
fi

REAL_USER="${SUDO_USER:-$USER}"
REAL_HOME="$(eval echo "~${REAL_USER}")"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [ -f /boot/firmware/config.txt ]; then
  BOOT_CFG="/boot/firmware/config.txt"
elif [ -f /boot/config.txt ]; then
  BOOT_CFG="/boot/config.txt"
else
  echo "[错误] 未找到 /boot/firmware/config.txt 或 /boot/config.txt"
  exit 1
fi

echo "======================================================================"
echo "  Open Duck Mini V2 · Pi Zero 2W 一键底层除雷与环境部署"
echo "  目标用户: ${REAL_USER} | 仓库路径: ${REPO_ROOT} | 配置: ${BOOT_CFG}"
echo "======================================================================"

echo "[1/6] 安装精简系统依赖 (dnsmasq-base / i2c-tools / alsa-utils / python3-rpi-lgpio)..."
apt-get update -y
apt-get install -y --no-install-recommends \
  git python3-pip python3-venv python3-dev \
  i2c-tools alsa-utils dnsmasq-base libopenblas0
apt-get install -y --no-install-recommends python3-rpi-lgpio 2>/dev/null || true
apt-get install -y --no-install-recommends cpufrequtils 2>/dev/null || true

echo "[2/6] 配置软件 I2C (/dev/i2c-3) 与 MAX98357A I2S (禁 HDMI 音频抢占 card 0)..."
cp -n "${BOOT_CFG}" "${BOOT_CFG}.bak.openduck" || true

# Disable hardware i2c_arm so GPIO2/3 are owned cleanly by i2c-gpio bus 3
sed -i -E 's/^[[:space:]]*dtparam=i2c_arm=on/# dtparam=i2c_arm=on (disabled by openduck for sw i2c-gpio)/' "${BOOT_CFG}"
# Disable onboard PWM audio so I2S MAX98357A is primary
sed -i -E 's/^[[:space:]]*dtparam=audio=on/# dtparam=audio=on (disabled by openduck for MAX98357A I2S)/' "${BOOT_CFG}"
# Disable KMS HDMI audio (vc4-kms-v3d -> vc4-kms-v3d,noaudio) so HDMI never steals ALSA card 0 on Bookworm
sed -i -E '/^[[:space:]]*dtoverlay=vc4-kms-v3d([[:space:]]*$|,)/ { /noaudio/! s/^[[:space:]]*(dtoverlay=vc4-kms-v3d[^[:space:]#]*)/\1,noaudio/ }' "${BOOT_CFG}"

# Always switch back to [all] before appending overlays so trailing [cm4]/[cm5] sections never mask Pi Zero 2W!
if ! grep -q '^dtoverlay=i2c-gpio,bus=3,' "${BOOT_CFG}"; then
  cat <<'EOF' >> "${BOOT_CFG}"

# --- Open Duck Mini V2: Software I2C (bus 3) + MAX98357A I2S Audio ---
[all]
dtoverlay=i2c-gpio,bus=3,i2c_gpio_sda=2,i2c_gpio_scl=3,i2c_gpio_delay_us=4
EOF
fi

if ! grep -q '^dtoverlay=hifiberry-dac' "${BOOT_CFG}"; then
  cat <<'EOF' >> "${BOOT_CFG}"
[all]
dtoverlay=hifiberry-dac
EOF
fi

# Ensure i2c-dev kernel module loads on boot
grep -q '^i2c-dev$' /etc/modules || echo 'i2c-dev' >> /etc/modules

# Bind ALSA dmix by symbolic card name (sndrpihifiberry) instead of fragile numeric card 0!
cat <<'EOF' > /etc/asound.conf
pcm.!default {
    type plug
    slave.pcm "openduck_dmix"
}
pcm.openduck_dmix {
    type dmix
    ipc_key 1024
    slave {
        pcm "hw:sndrpihifiberry,0"
        period_time 0
        period_size 1024
        buffer_size 4096
        rate 44100
    }
}
ctl.!default {
    type hw
    card sndrpihifiberry
}
EOF

echo "[3/6] 安装微雪 WCH CH343 + FTDI udev 规则 (/dev/ttyServo + 禁 ModemManager 抢占)..."
cat <<'EOF' > /etc/udev/rules.d/99-openduck-servo.rules
# Waveshare Bus Servo Adapter (A) — WCH CH343 USB-CDC (1a86:55d3)
SUBSYSTEM=="tty", ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="55d3", SYMLINK+="ttyServo", MODE="0666", ENV{ID_MM_DEVICE_IGNORE}="1"
# Waveshare / Generic CH340/CH341 fallback
SUBSYSTEM=="tty", ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="7523", SYMLINK+="ttyServo", MODE="0666", ENV{ID_MM_DEVICE_IGNORE}="1"
# Feetech FE-URT-1 / FTDI USB-Serial (set 1ms latency timer)
SUBSYSTEM=="tty", ATTRS{idVendor}=="0403", SYMLINK+="ttyServo", MODE="0666", ENV{ID_MM_DEVICE_IGNORE}="1"
ACTION=="add", SUBSYSTEM=="usb-serial", DRIVER=="ftdi_sio", ATTR{latency_timer}="1"
EOF

udevadm control --reload-rules && udevadm trigger || true

if systemctl list-unit-files | grep -q '^ModemManager\.service'; then
  systemctl disable --now ModemManager.service || true
fi

echo "[4/6] 锁定 CPU performance 满频 (1 GHz) 并赋予用户串口/I2C/音频权限..."
if [ -d /etc/default ]; then
  echo 'GOVERNOR="performance"' > /etc/default/cpufrequtils
fi
systemctl enable cpufrequtils 2>/dev/null || true
cat <<'EOF' > /etc/systemd/system/openduck-cpufreq.service
[Unit]
Description=Set CPU governor to performance for Open Duck Mini V2 50Hz ONNX
After=multi-user.target

[Service]
Type=oneshot
ExecStart=/bin/sh -c 'for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do [ -w "$g" ] && echo performance > "$g"; done'

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload && systemctl enable openduck-cpufreq.service || true
for gov in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
  [ -w "${gov}" ] && echo performance > "${gov}" || true
done

usermod -aG dialout,i2c,audio,gpio "${REAL_USER}" 2>/dev/null || true

echo "[5/6] 创建精简 Python 虚拟环境 ~/duck-env (--system-site-packages + --no-cache-dir 防 OOM)..."
VENV_DIR="${REAL_HOME}/duck-env"
sudo -u "${REAL_USER}" python3 -m venv --system-site-packages "${VENV_DIR}"
sudo -u "${REAL_USER}" "${VENV_DIR}/bin/pip" install --no-cache-dir --upgrade pip wheel
sudo -u "${REAL_USER}" "${VENV_DIR}/bin/pip" install --no-cache-dir -r "${SCRIPT_DIR}/requirements_pi.txt"

if [ -d "${REPO_ROOT}/Open_Duck_Mini_Runtime" ]; then
  # Install runtime package with --no-deps so legacy setup.cfg never pulls openai or pypot
  sudo -u "${REAL_USER}" "${VENV_DIR}/bin/pip" install --no-cache-dir --no-deps -e "${REPO_ROOT}/Open_Duck_Mini_Runtime"
fi

echo "[6/6] 完成！请重启树莓派使软件 I2C (/dev/i2c-3) 与 MAX98357A I2S 生效："
echo "  1) sudo reboot"
echo "  2) 重启后确认: ls -l /dev/ttyServo && i2cdetect -y 3 && aplay -l"
echo "  3) 运行 5 步体检向导: source ~/duck-env/bin/activate && python deploy/preflight_wizard.py"
echo "  4) 首飞海绵垫启动:   python deploy/pi_run_duck.py --web --standup-only --start-paused"
