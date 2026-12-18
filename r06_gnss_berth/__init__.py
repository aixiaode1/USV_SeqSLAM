"""r06 GNSS 降级定位切换与近泊位输出。

模块：
  - `monitor`：GNSS 单帧质量判据（quality / 卫星数 / PDOP / HDOP / 速度）+ 带迟滞的
    降级状态机（GNSS → GNSS_WEAK → DEAD_RECKONING → LOST），记录切换事件
  - `fusion`：经纬度 ↔ 局部坐标、GNSS/SLAM 松耦合融合（权重随状态与时间衰减）、
    近泊位双阈值检测（enter_dist / exit_dist + 最短停留）
  - `scripts/run_gnss_berth.py`：合成"遮挡-降级-回切"序列的定量实验
  - `tests/test_gnss_berth.py`：24 项单测

数据现状：三架次缺 `GNSS/*.nmea|csv`（`check_data` 报 WARN），因此本内容用合成 GNSS
序列验证状态机与融合逻辑；真实 NMEA/CSV 到位后按 `GnssObs` 字段直接喂入即可。
"""