# hand_cursor_sender_dual_1080p.py
import cv2, json, socket, time, math
import mediapipe as mp

# V2: 평면형 페이로드 (권장)  ex) {"lx":..,"ly":..,"rx":..,"ry":..,"lc":.., ...}
SEND_V2 = True
UDP2 = ("127.0.0.1", 7000)    # Unity의 UdpInputBridge_BuildSafe.default

# Y축 뒤집기(위=0, 아래=1로 보낼지 여부)
# - Unity 리시버에서 y를 뒤집지 않는다면 True로 바꿔줘.
Y_FLIP_FOR_V2 = True  # 기본은 False (리시버에서 y를 뒤집는 경우)

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# ===================== MediaPipe 설정 =====================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    model_complexity=0, max_num_hands=2,
    min_detection_confidence=0.6, min_tracking_confidence=0.6
)

def pinch_and_fist(hand):
    pts = hand.landmark if hasattr(hand, "landmark") else hand
    def d(a, b): return math.dist([a.x, a.y], [b.x, b.y])
    thumb, index, wrist = pts[4], pts[8], pts[0]
    scale = max(d(wrist, pts[9]), 1e-5)
    pinch = d(thumb, index) / scale < 0.35
    fist  = (pts[8].y > pts[6].y) and (pts[12].y > pts[10].y)
    return int(pinch), int(fist)

state = {
    "L":{"x":0.5,"y":0.5,"click":0,"hold":0,"v":0},
    "R":{"x":0.5,"y":0.5,"click":0,"hold":0,"v":0}
}
alpha = 0.5

# ===================== 카메라 오픈 & 1080p 요청 =====================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

ok, _ = cap.read()
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"[Camera] Requested 1920x1080, Actual {w}x{h}")

# ===================== 메인 루프 =====================
while True:
    ok, frame = cap.read()
    if not ok: continue
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)

    # reset visibility/click/hold
    for k in ("L","R"):
        state[k]["v"]=0; state[k]["click"]=0; state[k]["hold"]=0

    if res.multi_hand_landmarks and res.multi_handedness:
        n = min(len(res.multi_hand_landmarks), len(res.multi_handedness))
        for i in range(n):
            lm = res.multi_hand_landmarks[i]
            lab = res.multi_handedness[i].classification[0].label  # "Left"/"Right"
            key = "L" if lab[0].upper()=="L" else "R"

            x, y = lm.landmark[8].x, lm.landmark[8].y
            # 지터 완화를 위한 지수평활
            sx = alpha*x + (1-alpha)*state[key]["x"]
            sy = alpha*y + (1-alpha)*state[key]["y"]

            click, hold = pinch_and_fist(lm)
            state[key].update({"x":sx,"y":sy,"click":click,"hold":hold,"v":1})

    # ===================== 송신부 =====================
    ts = time.time()
    # V2 (평면형) : Unity UdpInputBridge_BuildSafe / UdpInputBridge 호환
    if SEND_V2:
        lx, ly = state["L"]["x"], state["L"]["y"]
        rx, ry = state["R"]["x"], state["R"]["y"]
        if Y_FLIP_FOR_V2:
            ly = 1.0 - ly
            ry = 1.0 - ry
        payload_v2 = {
            "lx": lx, "ly": ly,
            "rx": rx, "ry": ry,
            "lc": bool(state["L"]["click"]),
            "rc": bool(state["R"]["click"]),
            "lh": bool(state["L"]["hold"]),
            "rh": bool(state["R"]["hold"]),
            "lv": bool(state["L"]["v"]),
            "rv": bool(state["R"]["v"]),
            "ts": ts
        }
        try:
            sock.sendto(json.dumps(payload_v2).encode("utf-8"), UDP2)
        except OSError as e:
            print(f"[UDP V2] send error: {e}")

    # ===================== 디버그 렌더 =====================
    for key, yoff in (("L",30),("R",60)):
        if state[key]["v"]:
            cx = int(state[key]["x"]*frame.shape[1])
            cy = int(state[key]["y"]*frame.shape[0])
            cv2.circle(frame, (cx,cy), 12, (0,255,0), 2)
            cv2.putText(frame, f"{key} c:{state[key]['click']} h:{state[key]['hold']}",
                        (10,yoff), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    cv2.imshow("Dual Hand Cursor (1080p req)", frame)
    if cv2.waitKey(1) & 0xFF == 27: break  # ESC to quit

cap.release(); cv2.destroyAllWindows()