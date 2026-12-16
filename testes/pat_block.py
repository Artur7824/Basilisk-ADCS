import numpy as np
from Basilisk.architecture import messaging, sysModel
from Basilisk.utilities import RigidBodyKinematics as rbk

# Parâmetros globais
PAT_DT_S = 0.001                   # 1 kHz - taxa de update da malha
MAX_BEAM_ERR_URAD = 20.0           # meta de erro residual [urad]
PAT_KP = 0.60                      # proporcional
PAT_KI = 1.92                      # integral
PAT_KD = 0.0                       # derivativo

# FSM Mirrorcle A7M20.2-2000AL
FSM_MAX_TILT_DEG = 5.0             # Inclinação mecânica máxima (p.3): +-5.0 deg
FSM_FN_HZ = 1382.0                 # 1a ressonância típica - velocidade máxima de resposta mecânica (p.5, Fn = 1382 Hz)
FSM_Q_X = 83.5                     # Q eixo X (p.5)
FSM_Q_Y = 75.5                     # Q eixo Y (p.5)
FSM_LPF_HZ = 500.0                 # Low-pass recomendado (p.3)
FSM_REPEAT_MDEG = 1.0              # Incerteza em malha aberta (p.3): 1.0 mDeg

#QUAD-SENSOR PDQ30C
PDQ30C_GAIN_VA = 10000.0           # Transimpedance gain (p.1): 10,000 V/A
PDQ30C_OFFSET_TYP_V = 4e-3         # Offset típico (p.1): 0.4 - 7 mV
PDQ30C_NOMINAL_SUM_V = 6.0         # Tensão SUM nominal (p.2, faixa recomendada: 2 V a 10 V)
PDQ30C_NYQ_BW_HZ = 0.5 / PAT_DT_S  # Banda de Nyquist da amostragem (500 Hz para 1 kHz)

#a partir de dezembro de 2026 passa a ser illumination factor, em versões "antigas" era shadow factor
def eclipse_factor(payload):
    if hasattr(payload, "illuminationFactor"):
        return float(payload.illuminationFactor)
    return float(payload.shadowFactor)

'''
A dinâmica do malha é definida no tempo contínuo, mas a simulação roda em passos discretos de (1 ms).
Esse método é usado pra discretizar um sistema linear via ZOH.
-> 𝑥(𝑡+Δ𝑡)=𝑒^(𝑎⋅Δ𝑡)𝑥(𝑡)
-> M representa a "junção" das matrizes A e B do espaço de estado ~ Teorema de Van Loan
'''
def _expm(M):
    n = M.shape[0]
    sq = max(0, int(np.ceil(np.log2(max(np.linalg.norm(M, 1), 1e-16)))) + 1)
    A = M / 2.0 ** sq
    #Divide todos os elementos de M por 2 "sq" vezes, criando a matriz escalonada A<0.5, fazendo taylor convergir
    E = np.eye(n); T = np.eye(n)
    for k in range(1, 20): #calcula a série de taylor do 𝑒^(𝑎⋅Δ𝑡)
        T = T @ A / k
        E = E + T
    for _ in range(sq): #desfaz as divisões por 2
        E = E @ E
    return E

#estrutura de mensagens entre os blocos
def pat_pack(theta_xy, flag=False):
    #Empacota (theta_x, theta_y) [rad] + flag num AttGuidMsgPayload (sigma_BR = [tx, ty, flag])
    p = messaging.AttGuidMsgPayload()
    p.sigma_BR = [float(theta_xy[0]), float(theta_xy[1]), 1.0 if flag else 0.0]
    return p

def pat_unpack(payload):
    #faz a leitura inversa da mensagem do pat_pack
    s = np.array(payload.sigma_BR, dtype=float)
    return s[:2].copy(), bool(s[2] > 0.5)

def fsm_unpack_est(payload):
    """Lê o ângulo nominal do espelho usado como referência pelo PID incremental.
    Como o MEMS não possui sensor de posição interno, o erro físico de repetibilidade fica
    invisível ao controlador (que conhece apenas a posição comandada) e só é detectado pelo 4QD."""
    return np.array(payload.omega_RN_B[:2], dtype=float)

def mrp_to_tiptilt(sigma):
    #erro do ADCS(sigma_BR) -> ângulos tip/tilt
    q = np.array(rbk.MRP2EP(np.asarray(sigma, dtype=float)))
    if q[0] < 0.0:                      
        q = -q
    return 2.0 * np.arcsin(np.clip(q[1:3], -1.0, 1.0))

class QuadCellSensorModel(sysModel.SysModel): 
    def __init__(self, fovRad=np.radians(0.5),            #define o alcance linear do sensor (°) 
                       offsetStdV=PDQ30C_OFFSET_TYP_V,
                       sumVoltageV=PDQ30C_NOMINAL_SUM_V,  
                       extNoiseStdRad=0.0,                #sugestão do claude ruído externo ao detector (cintilação ou ruído de quantização do ADC)
                       seed=12345, maxExtrapS=0.25):
        super().__init__()
        self.ModelTag = "QuadCellSensor"
        self.fovRad = fovRad             
        self.offsetStdV = offsetStdV
        self.sumVoltageV = sumVoltageV

        k_b, temp_k, q_e = 1.380649e-23, 298.15, 1.602176634e-19                 #constante de Boltzmann, temp ambiente, carga do elétron
        i_ph = sumVoltageV / PDQ30C_GAIN_VA
        v_n_th = np.sqrt(4.0 * k_b * temp_k * PDQ30C_GAIN_VA * PDQ30C_NYQ_BW_HZ) #Ruído térmico de Johnson-Nyquist
        v_n_shot = PDQ30C_GAIN_VA * np.sqrt(2.0 * q_e * i_ph * PDQ30C_NYQ_BW_HZ) #Shot Noise
        sensor_noise_rad = (np.hypot(v_n_th, v_n_shot) / sumVoltageV) * fovRad   #converte volts em radianos de erro angular

        # Ruído total = piso do PDQ30C + ruído externo (cintilação/ADC)
        self.noiseStdRad = float(np.hypot(sensor_noise_rad, extNoiseStdRad))
        self.biasStdRad = (offsetStdV / sumVoltageV) * fovRad
        self.biasRad = np.zeros(2)

        self.maxExtrapS = maxExtrapS
        self.rng = np.random.default_rng(seed)
        self.delayBuffer = np.zeros(2)
        self._clearHold()

        self.attGuidInMsg = messaging.AttGuidMsgReader()
        self.fsmStateInMsg = messaging.AttGuidMsgReader()
        self.groundCommInMsg = messaging.AccessMsgReader()
        self.eclipseInMsg = messaging.EclipseMsgReader()

        self.quadErrOutMsg = messaging.AttGuidMsg()
        self.trueBeamOutMsg = messaging.AttGuidMsg()

    def _clearHold(self):
        self._twLast = None
        self._thLast = np.zeros(2)
        self._rateDiff = np.zeros(2)

    def Reset(self, CurrentSimNanos):
        self.delayBuffer = np.zeros(2)
        self.biasRad = self.rng.normal(0.0, self.biasStdRad, size=2)
        self._clearHold()
        self.quadErrOutMsg.write(pat_pack([0.0, 0.0], False), CurrentSimNanos, self.moduleID)
        self.trueBeamOutMsg.write(pat_pack([0.0, 0.0], False), CurrentSimNanos, self.moduleID)

    def _adcsTipTilt(self, now_ns):
        """Extrapolação linear (FOH) do erro de atitude do ADCS (10 Hz -> 1 kHz)."""
        pl = self.attGuidInMsg()                                                                #lê a última mensagem do ADCS
        tw = self.attGuidInMsg.timeWritten()                                                    #lê o instante de tempo
        if tw != self._twLast:
            th = mrp_to_tiptilt(pl.sigma_BR)
            if self._twLast is not None and tw > self._twLast:                                  #estima a velocidade angular
                self._rateDiff = (th - self._thLast) / ((tw - self._twLast) * 1e-9)
            self._thLast = th
            self._twLast = tw
        age = min(max((now_ns - self._twLast) * 1e-9, 0.0), self.maxExtrapS)                    #faz a projeção usando FOH, porém apenas por 0.25s
        return self._thLast + self._rateDiff * age

    def UpdateState(self, CurrentSimNanos):
        theta_adcs = self._adcsTipTilt(CurrentSimNanos)
        theta_fsm, _ = pat_unpack(self.fsmStateInMsg())
        theta_beam = theta_adcs - 2.0 * theta_fsm                                               # deflexão óptica = 2 x mecânica

        comm_ok = int(self.groundCommInMsg().hasAccess) == 1
        eclipse_ok = eclipse_factor(self.eclipseInMsg()) < 0.5
        fov_ok = np.linalg.norm(theta_beam) <= self.fovRad

        if not (comm_ok and eclipse_ok and fov_ok):                                             #verifica as condições para o enlace
            self.delayBuffer = np.zeros(2)
            self.quadErrOutMsg.write(pat_pack([0.0, 0.0], False), CurrentSimNanos, self.moduleID)
            self.trueBeamOutMsg.write(pat_pack(theta_beam, False), CurrentSimNanos, self.moduleID)
            return
        meas = theta_beam + self.biasRad + self.rng.normal(0.0, self.noiseStdRad, size=2)       #soma o erro real, offset e o ruído Gaussiano
        out = self.delayBuffer.copy()                                                           # latência de 1 ciclo (1 ms)
        self.delayBuffer = meas
        self.quadErrOutMsg.write(pat_pack(out, True), CurrentSimNanos, self.moduleID)
        self.trueBeamOutMsg.write(pat_pack(theta_beam, True), CurrentSimNanos, self.moduleID)

class PatPidController(sysModel.SysModel):
    def __init__(self, Kp=PAT_KP, Ki=PAT_KI, Kd=PAT_KD,
                 maxTiltRad=np.radians(FSM_MAX_TILT_DEG), integralLimit=0.05):
        super().__init__()
        self.ModelTag = "PatPid"
        self.Kp, self.Ki, self.Kd = Kp, Ki, Kd
        self.maxTiltRad = maxTiltRad
        self.integralLimit = integralLimit
        self.integralErr = np.zeros(2)         #erro acumulado
        self.prevErr = np.zeros(2)             #erro "anterior"
        self.wasLocked = False                 #evita o derivative-kick no instante em que o sensor trava o feixe
        self.lastTimeNanos = None

        self.quadErrInMsg = messaging.AttGuidMsgReader()  #Lê o erro ruidoso/atrasado
        self.fsmStateInMsg = messaging.AttGuidMsgReader() #Lê a posição mecânica nominal do FSM
        self.fsmCmdOutMsg = messaging.AttGuidMsg()        #angulo comandado ao FSM

    def _hold(self):
        self.integralErr = np.zeros(2)
        self.prevErr = np.zeros(2)
        self.wasLocked = False

    def Reset(self, CurrentSimNanos):
        self._hold()
        self.lastTimeNanos = None
        self.fsmCmdOutMsg.write(pat_pack([0.0, 0.0]), CurrentSimNanos, self.moduleID)

    def UpdateState(self, CurrentSimNanos):
        #esses primeiros blocos só extraem os dados das mensagens
        dt = 0.0 if self.lastTimeNanos is None else (CurrentSimNanos - self.lastTimeNanos) * 1e-9
        self.lastTimeNanos = CurrentSimNanos
        err, locked = pat_unpack(self.quadErrInMsg())
        theta_fsm = fsm_unpack_est(self.fsmStateInMsg())

        # evita derivative kick ao ligar
        if (not locked) or dt <= 0.0:
            self._hold()
            self.fsmCmdOutMsg.write(pat_pack([0.0, 0.0]), CurrentSimNanos, self.moduleID)
            return
        if not self.wasLocked:                                                              
            self.prevErr = err.copy()
            self.wasLocked = True

        deriv = (err - self.prevErr) / dt                                                            #calcula o termo derivativo
        self.prevErr = err.copy()                                                                    #calcula o termo proporcional
        integ_cand = np.clip(self.integralErr + err * dt, -self.integralLimit, self.integralLimit)   #calcula o termo integral

        corr = self.Kp * err + self.Ki * integ_cand + self.Kd * deriv                                # correção óptica [rad]
        cmd_raw = theta_fsm + 0.5 * corr                                                             #dessa forma garante que o FSM não vá pro 0
        cmd = np.clip(cmd_raw, -self.maxTiltRad, self.maxTiltRad)
        if np.all(cmd == cmd_raw):                                                                   
            self.integralErr = integ_cand                                                            # anti-windup (atuador satura - integrador congela)
        self.fsmCmdOutMsg.write(pat_pack(cmd), CurrentSimNanos, self.moduleID)

class MirrorcleFsmModel(sysModel.SysModel):
    def __init__(self, maxTiltRad=np.radians(FSM_MAX_TILT_DEG), lpfHz=FSM_LPF_HZ,
                 fnHz=FSM_FN_HZ, Qx=FSM_Q_X, Qy=FSM_Q_Y,
                 repeatabilityRad=np.radians(FSM_REPEAT_MDEG * 1e-3),
                 repeatCorrTimeS=0.1, seed=54321):
        super().__init__()
        self.ModelTag = "MirrorcleFsm"
        self.maxTiltRad = maxTiltRad
        self.lpfHz = lpfHz
        self.wn = 2.0 * np.pi * fnHz
        self.zeta = np.array([1.0 / (2.0 * Qx), 1.0 / (2.0 * Qy)])
        self.repeatabilityRad = repeatabilityRad
        self.repeatCorrTimeS = repeatCorrTimeS                         
        self.rng = np.random.default_rng(seed)
        self._phiDt = None
        self.fsmCmdInMsg = messaging.AttGuidMsgReader()
        self.fsmStateOutMsg = messaging.AttGuidMsg()
        self._clear()

    def _sections(self):
        #filtro Butterworth de 4° ordem
        wc = 2.0 * np.pi * self.lpfHz
        return [(2, wc, np.sin(np.pi / 8.0)), (2, wc, np.sin(3.0 * np.pi / 8.0))]

    def _clear(self):
        # 4 estados do filtro Butterworth + 2 estados mecânicos do espelho [theta, omega]
        self._n = 6
        self._x = np.zeros((2, self._n))
        self.repeatState = np.zeros(2)
        self.lastTimeNanos = None
        self._phiDt = None

    def _discretize(self, dt):
        if self._phiDt == dt:                          #Como o passo da simulação é constante, o loop roda só no primeiro ciclo
            return
        self._phi, self._gam = [], []
        n = self._n
        for z in self.zeta:

            # Monta o espaço de estados contínuo (dx/dt = A*x + B*u) em 3 blocos de 2ª ordem em cascata:
            # Bloco 1 (x0,x1): Filtro LPF estágio 1 | Bloco 2 (x2,x3): Filtro LPF estágio 2 | Bloco 3 (x4,x5): Espelho

            # Cada bloco de 2a ordem obedece a: y'' = -w^2 * y - 2*zeta*w * y' + w^2 * u
            # Definindo x[i] = y (posicao) e x[i+1] = y' (velocidade), obtemos duas equacoes de 1a ordem:
            #   x[i]'   = 0 * x[i] + 1 * x[i+1] + 0 * u
            #   x[i+1]' = -w^2 * x[i] - 2*zeta*w * x[i+1] + w^2 * u

            # Na forma matricial x' = A*x + B*u:
            #   [ x[i]'   ]   [  0        1      ] [ x[i]   ]   [  0  ]
            #   [ x[i+1]' ] = [ -w^2   -2*zeta*w ] [ x[i+1] ] + [ w^2 ] * u

            A = np.zeros((n, n)); B = np.zeros(n)
            i, prev = 0, None
            for kind, wc, zt in self._sections():
                A[i, i + 1] = 1.0
                A[i + 1, i] = -wc ** 2
                A[i + 1, i + 1] = -2.0 * zt * wc
                (B.__setitem__(i + 1, wc ** 2) if prev is None else A.__setitem__((i + 1, prev), wc ** 2))
                prev, i = i, i + 2
            A[i, i + 1] = 1.0                       
            A[i + 1, i] = -self.wn ** 2
            A[i + 1, i + 1] = -2.0 * z * self.wn
            (B.__setitem__(i + 1, self.wn ** 2) if prev is None else A.__setitem__((i + 1, prev), self.wn ** 2))

            #Discretização via Matriz Aumentada M (Teorema de Van Loan)
            M = np.zeros((n + 1, n + 1))
            M[:n, :n] = A * dt
            M[:n, n] = B * dt
            E = _expm(M)
            self._phi.append(E[:n, :n])
            self._gam.append(E[:n, n])

        self._phiDt = dt

    def Reset(self, CurrentSimNanos):
        self._clear()
        self.fsmStateOutMsg.write(pat_pack([0.0, 0.0]), CurrentSimNanos, self.moduleID)

    def UpdateState(self, CurrentSimNanos):
        if self.lastTimeNanos is None:
            self.lastTimeNanos = CurrentSimNanos
            self.fsmStateOutMsg.write(pat_pack([0.0, 0.0]), CurrentSimNanos, self.moduleID)
            return
        dt = (CurrentSimNanos - self.lastTimeNanos) * 1e-9
        self.lastTimeNanos = CurrentSimNanos
        if dt <= 0.0:
            return
        theta_cmd, _ = pat_unpack(self.fsmCmdInMsg())
        u = np.clip(theta_cmd, -self.maxTiltRad, self.maxTiltRad)

        self._discretize(dt)
        for ax in range(2):
            self._x[ax] = self._phi[ax] @ self._x[ax] + self._gam[ax] * u[ax]
        theta_mech = self._x[:, -2].copy()
        omega_mech = self._x[:, -1].copy()

        # Gauss-Markov 1a ordem, mesmo desvio-padrão
        a = np.exp(-dt / self.repeatCorrTimeS)
        self.repeatState = a * self.repeatState + np.sqrt(1.0 - a * a) * \
            self.rng.normal(0.0, self.repeatabilityRad, size=2)
        rep = self.repeatState
        out = pat_pack(theta_mech + rep)
        out.omega_BR_B = [float(omega_mech[0]), float(omega_mech[1]), 0.0]
        out.omega_RN_B = [float(theta_mech[0]), float(theta_mech[1]), 0.0]   # estimativa nominal p/ o PID
        self.fsmStateOutMsg.write(out, CurrentSimNanos, self.moduleID)
