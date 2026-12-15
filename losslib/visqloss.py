import numpy as np
import torch
#from torch.utils.checkpoint import checkpoint
import torchaudio
try:
    import losslib.wfilters as wf
except:
    import wfilters as wf

def erb(f_hz):
    # Glasberg & Moore (1990) equivalent rectangular bandwidth
    return 24.7 + f_hz / 9.265

def erb_space(f_min, f_max, n_filters):
    # center frequencies uniformly spaced on the ERB scale
    ear_q, min_bw = 9.26449, 24.7
    return -(ear_q * min_bw)+np.exp(np.arange(n_filters, 0, -1)*(-np.log(f_max+ear_q*min_bw)+np.log(f_min + ear_q * min_bw))/n_filters)*(f_max + ear_q * min_bw)

def erb_gammatone_coeffs(fs, n_chan, f_min=50.0, f_max=None):
    """Slaney ERB gammatone as a cascade of 4 biquads per channel.
    Returns b: (4, n_chan, 3), a: (n_chan, 3)."""
    f_max = f_max or fs / 2
    T = 1.0 / fs
    cf = erb_space(f_min, f_max, n_chan)
    B = 1.019 * 2 * np.pi * erb(cf)

    cos_, sin_, e = np.cos(2 * cf * np.pi * T), np.sin(2 * cf * np.pi * T), np.exp(B * T)
    sq_p, sq_m = np.sqrt(3 + 2 ** 1.5), np.sqrt(3 - 2 ** 1.5)

    A0 = T * np.ones_like(cf)
    A1 = np.stack([                                     # (4, n_chan)
        -(2 * T * cos_ / e + 2 * sq_p * T * sin_ / e) / 2,
        -(2 * T * cos_ / e - 2 * sq_p * T * sin_ / e) / 2,
        -(2 * T * cos_ / e + 2 * sq_m * T * sin_ / e) / 2,
        -(2 * T * cos_ / e - 2 * sq_m * T * sin_ / e) / 2,
    ])

    a = np.stack([np.ones_like(cf), -2 * cos_ / e, np.exp(-2 * B * T)], axis=-1)
    b = np.stack([np.broadcast_to(A0, A1.shape), A1, np.zeros_like(A1)], axis=-1)

    # unit gain at each center frequency, evaluated on the unit circle
    z = np.exp(2j * np.pi * cf / fs)
    zi = np.stack([np.ones_like(z), z ** -1, z ** -2]).T          # (n_chan, 3)
    H = np.prod((b * zi[None]).sum(-1), axis=0) / ((a * zi).sum(-1) ** 4)
    b = b / np.abs(H)[None, :, None] ** 0.25                       # spread across sections

    return b.astype(np.float32), a.astype(np.float32)

def gammatone_filterbank_matrix(fs, nfft, n_chan, f_min=50.0, f_max=None, order=4):
    """Returns (n_filters, n_fft//2+1) numpy array of squared-magnitude gammatone
    responses evaluated at the STFT bin frequencies."""
    f_max = f_max or fs / 2
    cfs = erb_space(f_min, f_max, n_chan)               # center freqs
    b = 1.019 * erb(cfs)                                # Slaney bandwidth per filter

    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)          # (n_fft//2+1,)
    # broadcast: (n_filters, 1) vs (1, n_bins)
    resp = (1.0 + ((freqs[None, :] - cfs[:, None]) / b[:, None]) ** 2) ** (-order)

    resp /= resp.max(axis=1, keepdims=True)             # normalize each filter to unit peak
    return resp.astype(np.float32)

class ViSQOLoss(torch.nn.Module):
    def __init__(self, fs=48000, mode=0, patching='loss'):
        super().__init__()
        self.fs = fs
        self.nfft = int(round(0.080 * fs))
        self.nstep = int(round(0.020 * fs))
        self.gtonechan = 32
        self.floor_abs = -45
        self.floor_rel = 45

        self.nsim_wlen, self.nsim_sigma = 3, 0.5
        d = torch.arange(self.nsim_wlen) - self.nsim_wlen // 2
        g = torch.exp(-d.to(torch.float32) ** 2 / (2 * self.nsim_sigma ** 2))
        g = g / g.sum()
        w = torch.outer(g, g).reshape(1, 1, self.nsim_wlen, self.nsim_wlen)
        self.register_buffer("nsim_win", w, persistent=False)

        match mode:
            case 0:
                self.NSIM2Q = NSIM_mean()
            case 1:
                self.NSIM2Q = SVR_MOS()
            case 2:
                self.NSIM2Q = poly_MOS()
            case _:
                raise Exception("Error: Unknown NSIM to MOS mode specified")

        match patching:
            case 'ref':
                self.Pstart, self.Pmargin = None, 2
            case 'loss':
                self.Pstart, self.Pmargin = 0, 0
            case _:
                if (type(patching)==list or type(patching)==tuple) and len(patching)==2 and type(patching[0])==type(patching[1]) and type(patching[0])==int:
                    self.Pstart, self.Pmargin = patching[0], patching[1]
                elif type(patching)==dict and 'Pstart' in patching.keys() and 'Pmargin' in patching.keys():
                    self.Pstart, self.Pmargin = patching['Pstart'], patching['Pmargin']
                else:
                    raise Exception('Error: Provided patching value not valid!')
                
    def forward(self, predictions, targets):
        """
        Args:
            predictions (torch.Tensor): The model's predictions.
            targets (torch.Tensor): The ground truth labels or targets.

        Returns:
            torch.Tensor: The computed loss value.
        """
        #input check
        if predictions.shape != targets.shape:
            raise Exception("Error: Input dimensions do not match!")
        if predictions.ndim < 1 or predictions.ndim > 2:
            raise Exception("Error: Expected input of shape (,T) or (B,T)!")
        if predictions.ndim == 1:
            predictions = predictions.unsqueeze(0)
            targets = targets.unsqueeze(0)

        # 0.0. mid channel extraction and zero padding removal omitted
            # signal shape assumed to be Batch x Time
        # 1. power alignment (may ned to be solved somehow later)
        pred = self.pwr_align(predictions, targets)
        # 2. gammatone spectrogram
        Ggram_p, Ggram_t = self.gtone(pred, targets)
        L = Ggram_t.amax(dim=(-2, -1))
            # change to the following if low on memory during calculation
            # Ggram_p, Ggram_t = checkpoint(self.gtone, pred, targets, use_reentrant=False)
        # 3. patch creation
        Patch_p = self.patchify(Ggram_p)
        Patch_t = self.patchify(Ggram_t)
        # 4. patch and subpatch alignment omitted
        # 5. NSIM
        NSIM = self.calc_NSIM(Patch_p, Patch_t, L)
        # 6. NSIM2MOS
        MOS = self.NSIM2Q(NSIM)

        return MOS.mean()   # because everything until now was batched

    def pwr_align(self, p, t):
        Pp = torch.mean(torch.square(torch.abs(p)), dim=-1, keepdim=True)
        Pt = torch.mean(torch.square(torch.abs(t)), dim=-1, keepdim=True)
        return torch.sqrt(torch.clamp(Pt, min=1e-12))*p/torch.sqrt(torch.clamp(Pp, min=1e-12))

    def gtone(self, p, t):
        Ggram_p = self._gtone(p)
        Ggram_t = self._gtone(t)

        # absolute floor
        Ggram_p = torch.clamp(Ggram_p, min=self.floor_abs)
        Ggram_t = torch.clamp(Ggram_t, min=self.floor_abs)
        # per-frame floor
        ff_p = Ggram_p.amax(dim=-2, keepdim=True)
        ff_t = Ggram_t.amax(dim=-2, keepdim=True)
        frame_floor = torch.maximum(ff_p, ff_t).detach() - self.floor_rel
        Ggram_p = torch.maximum(Ggram_p, frame_floor)
        Ggram_t = torch.maximum(Ggram_t, frame_floor)

        # shift so absolute min is at 0
        f_p = Ggram_p.amin(dim=(-2, -1), keepdim=True)
        f_t = Ggram_t.amin(dim=(-2, -1), keepdim=True)
        floor = torch.minimum(f_p, f_t).detach()

        return Ggram_p - floor, Ggram_t - floor

    def _gtone(self, x):
        raise NotImplementedError

    def patchify(self, G, Plen=30, Phop=None):
        """(B, chan, T_in_frames) -> (B, T_in_patches, chan, Plen)"""
        Pstart = Plen // 2 - 1 if self.Pstart is None else self.Pstart
        Phop = Plen if Phop is None else Phop
        F = G.shape[-1]
        n = (F - Pstart - Plen - self.Pmargin) // Phop + 1          # n of patches
        if n < 1:
            raise ValueError(f"need at least {Pstart + Plen + self.Pmargin} frames, got {F}")
        G = G[..., Pstart:Pstart + (n-1)*Phop + Plen]
        return G.unfold(-1, Plen, Phop).movedim(-2, -3) # movedim to make it (..., chan, Plen)

    def calc_NSIM(self, p, t, L=None):
        """(B, T_in_patches, chan, Plen) x2 -> (B, T_in_patches, chan', Plen')"""
        B, P = t.shape[:2]
        x = p.reshape(B * P, 1, *p.shape[-2:])
        y = t.reshape(B * P, 1, *t.shape[-2:])
        w = self.nsim_win.to(x.dtype)

        def loc(v):
            v = torch.nn.functional.pad(v, (1, 1, 1, 1), mode="replicate")
            return torch.nn.functional.conv2d(v, w)

        mu_x, mu_y = loc(x), loc(y)
        mu_x2, mu_y2, mu_xy = mu_x ** 2, mu_y ** 2, mu_x * mu_y

        var_x = torch.clamp(loc(x * x) - mu_x2, min=0.0)
        var_y = torch.clamp(loc(y * y) - mu_y2, min=0.0)
        cov = loc(x * y) - mu_xy

        # the 2015 paper's form is right, including the /2 on C3, but the reference
        # hardcodes intensity_range = 1.0 (neurogram_similiarity_index_measure.h:44),
        # so both collapse to constants independent of the spectrogram's range
        intensity_range = 1.0
        C1 = (0.01 * intensity_range) ** 2          # 1e-4
        C3 = (0.03 * intensity_range) ** 2 / 2      # 4.5e-4

        lum = (2 * mu_xy + C1) / (mu_x2 + mu_y2 + C1)
        stru = (cov + C3) / (torch.sqrt(var_x * var_y + 1e-12) + C3)

        nsim = lum*stru
        return nsim.reshape(B, P, *nsim.shape[-2:])

class ViSQOLoss_f(ViSQOLoss):
    def __init__(self, fs=48000, mode=0, patching='loss'):
        super().__init__(fs, mode, patching)
        gt_mat = gammatone_filterbank_matrix(self.fs, self.nfft, self.gtonechan, f_min=50)
        self.register_buffer("gt_mat", torch.from_numpy(gt_mat), persistent=False)
        self.register_buffer("window", torch.hann_window(self.nfft), persistent=False)

    def _gtone(self, x):
        X = torch.stft(
            x, n_fft=self.nfft, hop_length=self.nstep, win_length=self.nfft,
            window=self.window.to(x.dtype), return_complex=True, center=True,
        )
        P_xx = X.real ** 2 + X.imag ** 2
        Ggram = torch.einsum("cb,...bt->...ct", self.gt_mat.to(P_xx.dtype), P_xx)
        # reference converts the RMS, not the power: 10*log10(sqrt(P)) == 5*log10(P)
        Ggram_log = 5*torch.log10(torch.clamp(Ggram, min=1e-12))
        return Ggram_log

class ViSQOLoss_t(ViSQOLoss):
    def __init__(self, fs=48000, mode=0, patching='loss'):
        super().__init__(fs, mode, patching)
        b, a = erb_gammatone_coeffs(fs, self.gtonechan, f_min=50)
        self.register_buffer("b_coeffs", torch.from_numpy(b), persistent=False)
        self.register_buffer("a_coeffs", torch.from_numpy(a), persistent=False)

    def _gtone(self, x):
        y = x.unsqueeze(-2).expand(-1, self.gtonechan, -1)          # (B, chan, T)
        for k in range(4):
            y = torchaudio.functional.lfilter(
                y, self.a_coeffs.to(y.dtype), self.b_coeffs[k].to(y.dtype),
                clamp=False, batching=True,
            )
        Ggram = (y**2).unfold(-1, self.nfft, self.nstep).mean(dim=-1)   # (B, chan, T_in_frames)
        # reference converts the RMS, not the power: 10*log10(sqrt(P)) == 5*log10(P)
        return 5*torch.log10(torch.clamp(Ggram, min=1e-12))

class NSIM_mean(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return -torch.mean(x)

class SVR_MOS(torch.nn.Module):
    """libsvm nu-SVR (RBF) mapping a 32-band fvnsim vector to MOS-LQO."""

    def __init__(self, model_path="visqol/model/libsvm_nu_svr_model.txt", n_feat=32):
        super().__init__()
        coef, sv, gamma, rho = self._parse(model_path, n_feat)
        self.gamma, self.rho = gamma, rho
        self.register_buffer("sv_coef", torch.from_numpy(coef), persistent=False)  # (n_sv,)
        self.register_buffer("sv", torch.from_numpy(sv), persistent=False)         # (n_sv, n_feat)

    @staticmethod
    def _parse(path, n_feat):
        gamma = rho = None
        coef, sv = [], []
        with open(path) as f:
            for line in f:                       # header
                tok = line.split()
                if not tok:
                    continue
                if tok[0] == "gamma":
                    gamma = float(tok[1])
                elif tok[0] == "rho":
                    rho = float(tok[1])
                elif tok[0] == "SV":
                    break
            for line in f:                       # support vectors
                tok = line.split()
                if not tok:
                    continue
                coef.append(float(tok[0]))
                vec = np.zeros(n_feat, dtype=np.float64)
                for item in tok[1:]:
                    i, v = item.split(":")
                    vec[int(i) - 1] = float(v)
                sv.append(vec)
        return np.asarray(coef, dtype=np.float64), np.stack(sv), gamma, rho

    def predict(self, fvnsim):
        """(B, n_feat) fvnsim -> (B,) MOS-LQO"""
        sv = self.sv.to(fvnsim.dtype)
        d2 = (fvnsim.unsqueeze(1) - sv.unsqueeze(0)).pow(2).sum(-1)   # (B, n_sv)
        k = torch.exp(-self.gamma * d2)
        return k @ self.sv_coef.to(fvnsim.dtype) - self.rho

    def forward(self, x):
        """(B, T_in_patches, chan, Plen) NSIM map -> (B,) MOS-LQO"""
        return self.predict(x.mean(dim=(-1, -3)))

class poly_MOS(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        pass