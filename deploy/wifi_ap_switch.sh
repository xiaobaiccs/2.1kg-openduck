#!/usr/bin/env bash
# Open Duck Mini V2 树莓派 Zero 2W 一键 Wi-Fi 热点（AP）/ 路由器（STA）切换脚本
# 适用于 Raspberry Pi OS Bookworm / Trixie + NetworkManager (nmcli)
#
# 用法：
#   sudo bash deploy/wifi_ap_switch.sh ap                 # 开启户外热点 OpenDuck-V2 (密码 openduck123, IP 192.168.4.1)
#   sudo bash deploy/wifi_ap_switch.sh ap MyDuck 12345678 # 自定义热点名与密码
#   sudo bash deploy/wifi_ap_switch.sh sta                # 切回连接家用路由器 / 手机热点
#   bash deploy/wifi_ap_switch.sh status                  # 查看当前 Wi-Fi 模式与 IP

set -euo pipefail

CON_NAME="openduck-ap"
IFACE="${WIFI_IFACE:-wlan0}"
AP_SSID="${2:-OpenDuck-V2}"
AP_PSK="${3:-openduck123}"
AP_IP="192.168.4.1/24"

if ! command -v nmcli >/dev/null 2>&1; then
  echo "[错误] 未找到 nmcli（NetworkManager）。"
  echo "请确认使用 Raspberry Pi OS Bookworm/Trixie 或安装 network-manager。"
  exit 1
fi

MODE="${1:-status}"

case "$MODE" in
  ap)
    if [ "${EUID:-$(id -u)}" -ne 0 ]; then
      echo "请使用 sudo 运行：sudo bash $0 ap"
      exit 1
    fi
    if [ "${#AP_PSK}" -lt 8 ]; then
      echo "[错误] Wi-Fi WPA2 密码长度必须 >= 8 位。"
      exit 1
    fi
    if [ "$AP_PSK" = "openduck123" ]; then
      echo "[安全提示] 正在使用公开默认密码 openduck123！实机户外首飞强烈建议指定专属强密码："
      echo "           sudo bash $0 ap ${AP_SSID} <你的8位以上强密码>"
    fi
    # Ignore SIGHUP so cutting over from SSH Wi-Fi never aborts the script mid-configuration!
    trap '' HUP
    echo ">>> 正在预配置 ${IFACE} 2.4GHz 热点 ${AP_SSID} (${AP_IP}) 并原子拉起..."
    nmcli connection delete "$CON_NAME" >/dev/null 2>&1 || true
    nmcli connection add type wifi ifname "$IFACE" con-name "$CON_NAME" autoconnect no ssid "$AP_SSID" \
      802-11-wireless.mode ap \
      802-11-wireless.band bg \
      ipv4.method shared \
      ipv4.addresses "$AP_IP" \
      ipv6.method ignore \
      wifi-sec.key-mgmt wpa-psk \
      wifi-sec.psk "$AP_PSK"
    nmcli connection up "$CON_NAME"
    echo ">>> 已开启！手机连接 Wi-Fi「${AP_SSID}」（密码: ${AP_PSK}），"
    echo "    浏览器打开: http://192.168.4.1:8080"
    ;;
  sta)
    if [ "${EUID:-$(id -u)}" -ne 0 ]; then
      echo "请使用 sudo 运行：sudo bash $0 sta"
      exit 1
    fi
    trap '' HUP
    echo ">>> 正在关闭 AP 热点并切回日常 Wi-Fi 客户端模式..."
    nmcli connection down "$CON_NAME" >/dev/null 2>&1 || true
    nmcli connection delete "$CON_NAME" >/dev/null 2>&1 || true
    nmcli radio wifi on
    nmcli device connect "$IFACE" || true
    sleep 2
    echo ">>> 当前 IP："
    ip -4 -brief addr show "$IFACE" || hostname -I
    ;;
  status)
    echo "=== Wi-Fi 设备状态 ==="
    nmcli -t -f DEVICE,TYPE,STATE,CONNECTION device status | grep -E "wifi|${IFACE}" || true
    echo "=== IPv4 地址 ==="
    ip -4 -brief addr show "$IFACE" 2>/dev/null || hostname -I
    ;;
  *)
    echo "用法: $0 {ap [SSID] [PSK>=8位] | sta | status}"
    exit 1
    ;;
esac
