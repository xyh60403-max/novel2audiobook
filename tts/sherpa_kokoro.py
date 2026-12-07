"""sherpa-onnx 本地多说话人 Kokoro 后端（零 torch / 零 spacy / 纯 ONNX CPU 推理）。

适配模型：
  - kokoro-int8-multi-lang-v1_1（103 说话人，推荐，默认目录 models/kokoro-multi-lang）
  - kokoro-multi-lang-v1_0（54 说话人，models/kokoro-v1_0）

关键 Windows 11 兼容性修复（k2-fsa/sherpa-onnx#3059）：
  Windows 11 自带老旧的 C:\\Windows\\System32\\onnxruntime.dll（1.17.1，仅支持 API [1, 17]）。
  若直接 import sherpa_onnx，Windows DLL 搜索顺序可能劫持加载系统旧 DLL，导致报：
    "The requested API version [28] is not available, only API versions [1, 17] are supported"
  因此本模块在 import sherpa_onnx 之前，先按 importlib.util.find_spec 定位虚拟环境内的
  新版 onnxruntime.dll（优先 sherpa_onnx/lib，其次 onnxruntime/capi），通过
  os.add_dll_directory + ctypes.CDLL 预加载到当前进程，彻底绕开 System32 旧 DLL。

voice → speaker id 映射约定（方案 C）：
  1. "sid:12"        -> 直接解析整数 sid=12（越界则降级 narrator sid=0 并告警）
  2. "name:zf_001"   -> 按说话人名称表反查（支持内置表与常见 Kokoro 命名）
  3. 无前缀字符串     -> 先按名称查，查不到再按纯数字解析，仍失败则降级 default_sid=0 并告警
"""

from __future__ import annotations

import array
import ctypes
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

from tts.base import (
    TARGET_CHANNELS,
    TARGET_SAMPLE_RATE,
    TARGET_SAMPLE_WIDTH,
    AudioData,
    TTSBackend,
    TTSBackendUnavailableError,
    TTSError,
)

DEFAULT_MODEL_DIR = "models/kokoro-multi-lang"

# Kokoro v1.1-zh 常用中文/英文说话人名称表（若运行期模型暴露 speaker_names 则优先以模型为准）
# 参考 k2-fsa/sherpa-onnx kokoro-multi-lang-v1_1 官方映射
_KOKORO_V1_1_NAMES: tuple[str, ...] = (
    "af_maple", "af_sol", "bf_vale",
    *(f"zf_{i:03d}" for i in range(1, 100)),
    *(f"zm_{i:03d}" for i in range(1, 100)),
)


def _float_samples_to_pcm16(samples: Iterable[float]) -> bytes:
    """将 [-1.0, 1.0] 浮点波形安全转换为 16-bit 有符号小端 PCM 字节流。"""
    pcm = array.array("h")
    for s in samples:
        val = float(s)
        if val > 1.0:
            val = 1.0
        elif val < -1.0:
            val = -1.0
        pcm.append(int(round(val * 32767.0)))
    if sys.byteorder != "little":
        pcm.byteswap()
    return pcm.tobytes()


def _preload_windows_onnxruntime() -> Path | None:
    """
    在 Windows 上 import sherpa_onnx 前预加载虚拟环境内的新版 onnxruntime.dll，
    避免被 C:\\Windows\\System32\\onnxruntime.dll (1.17.1) 劫持。
    仅使用 importlib.util.find_spec 探测路径，避免触发提前 import。
    """
    if sys.platform != "win32":
        return None

    candidate_dirs: list[Path] = []
    for pkg_name, subdirs in (
        ("sherpa_onnx", ("lib", "")),
        ("sherpa_onnx_core", ("lib", "")),
        ("onnxruntime", ("capi", "")),
    ):
        spec = importlib.util.find_spec(pkg_name)
        if not spec or not spec.submodule_search_locations:
            continue
        for loc in spec.submodule_search_locations:
            base = Path(loc)
            for sub in subdirs:
                d = base / sub if sub else base
                if d.is_dir():
                    candidate_dirs.append(d)

    for dll_dir in candidate_dirs:
        dll_path = dll_dir / "onnxruntime.dll"
        if dll_path.is_file():
            try:
                if hasattr(os, "add_dll_directory"):
                    os.add_dll_directory(str(dll_dir))
                ctypes.CDLL(str(dll_path))
                return dll_path
            except OSError:
                continue
    return None


def _compute_model_version(model_dir: Path, model_file: Path | None) -> str:
    variant = model_dir.name or "kokoro"
    if model_file and model_file.is_file():
        size_hex = f"{model_file.stat().st_size:x}"
        return f"sherpa-kokoro-{variant}-{size_hex}"
    return f"sherpa-kokoro-{variant}"


class SherpaKokoroBackend(TTSBackend):
    """基于 sherpa-onnx 的本地多说话人 Kokoro 后端。"""

    name = "sherpa_kokoro"

    def __init__(
        self,
        model_dir: str | Path | None = None,
        num_threads: int = 2,
        default_sid: int = 0,
        log: Callable[[str], None] | None = None,
        _tts_factory: Callable[[Path], Any] | None = None,
    ):
        env_dir = (os.environ.get("SHERPA_KOKORO_DIR") or "").strip()
        self.model_dir = Path(model_dir or env_dir or DEFAULT_MODEL_DIR)
        self.num_threads = max(1, int(num_threads))
        self.default_sid = max(0, int(default_sid))
        self._log = log or (lambda msg: print(msg, file=sys.stderr))
        self._tts_factory = _tts_factory

        self._tts: Any = None
        self._num_speakers: int = 1
        self._name_to_sid: dict[str, int] = {}

        model_file = self._find_model_file()
        self.model_version = _compute_model_version(self.model_dir, model_file)

    def _find_model_file(self) -> Path | None:
        for fname in ("model.int8.onnx", "model.onnx"):
            cand = self.model_dir / fname
            if cand.is_file():
                return cand
        return None

    def _validate_model_files(self) -> tuple[Path, Path, Path, list[Path]]:
        if not self.model_dir.is_dir():
            raise TTSBackendUnavailableError(
                f"找不到 sherpa-onnx Kokoro 模型目录: {self.model_dir} "
                "（可通过环境变量 SHERPA_KOKORO_DIR 指定）"
            )
        model_file = self._find_model_file()
        if model_file is None:
            raise TTSBackendUnavailableError(
                f"模型目录缺少 model.int8.onnx 或 model.onnx: {self.model_dir}"
            )
        voices_file = self.model_dir / "voices.bin"
        tokens_file = self.model_dir / "tokens.txt"
        for req in (voices_file, tokens_file):
            if not req.is_file():
                raise TTSBackendUnavailableError(f"模型目录缺少必需文件: {req}")

        lexicons = sorted(self.model_dir.glob("lexicon-*.txt"))
        if not lexicons:
            raise TTSBackendUnavailableError(
                f"模型目录缺少词典文件 lexicon-*.txt: {self.model_dir}"
            )
        return model_file, voices_file, tokens_file, lexicons

    def _build_speaker_name_map(self, tts_obj: Any) -> dict[str, int]:
        mapping: dict[str, int] = {}
        # 优先使用运行期模型直接暴露的 speaker_names（若存在）
        names_attr = getattr(tts_obj, "speaker_names", None)
        if isinstance(names_attr, dict):
            for k, v in names_attr.items():
                if isinstance(k, str) and isinstance(v, int):
                    mapping[k.lower()] = v
                elif isinstance(k, int) and isinstance(v, str):
                    mapping[v.lower()] = k
        elif isinstance(names_attr, (list, tuple)):
            for idx, name in enumerate(names_attr):
                if isinstance(name, str) and name.strip():
                    mapping[name.strip().lower()] = idx

        # 若目录内有 speakers.txt（每行一个名字或 "id name"），补充映射
        speakers_txt = self.model_dir / "speakers.txt"
        if not mapping and speakers_txt.is_file():
            for idx, line in enumerate(speakers_txt.read_text(encoding="utf-8").splitlines()):
                parts = line.strip().split()
                if len(parts) == 1:
                    mapping[parts[0].lower()] = idx
                elif len(parts) >= 2 and parts[0].isdigit():
                    mapping[parts[1].lower()] = int(parts[0])

        # 兜底：若仍为空，对常见 v1_1 名称做基本序号映射（不超过 num_speakers）
        if not mapping:
            for idx, name in enumerate(_KOKORO_V1_1_NAMES[: self._num_speakers]):
                mapping[name.lower()] = idx
        return mapping

    def warmup(self) -> None:
        self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        if self._tts is not None:
            return

        if self._tts_factory is not None:
            try:
                self._tts = self._tts_factory(self.model_dir)
            except TTSBackendUnavailableError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise TTSBackendUnavailableError(f"初始化 sherpa-onnx 失败: {exc}") from exc
            self._num_speakers = max(1, int(getattr(self._tts, "num_speakers", 1)))
            self._name_to_sid = self._build_speaker_name_map(self._tts)
            return

        model_file, voices_file, tokens_file, lexicons = self._validate_model_files()
        self.model_version = _compute_model_version(self.model_dir, model_file)

        if importlib.util.find_spec("sherpa_onnx") is None:
            raise TTSBackendUnavailableError(
                "未安装 sherpa-onnx。请离线安装 sherpa-onnx 与 sherpa-onnx-core 的 wheel："
                "pip install --no-index --find-links=_wheels sherpa-onnx sherpa-onnx-core"
            )

        preloaded = _preload_windows_onnxruntime()

        try:
            import sherpa_onnx  # type: ignore[import-not-found]
        except Exception as exc:  # noqa: BLE001
            raise TTSBackendUnavailableError(f"导入 sherpa_onnx 失败: {exc}") from exc

        kokoro_kwargs: dict[str, Any] = {
            "model": str(model_file),
            "voices": str(voices_file),
            "tokens": str(tokens_file),
            "lexicon": ",".join(str(p) for p in lexicons),
        }
        data_dir = self.model_dir / "espeak-ng-data"
        if data_dir.is_dir():
            kokoro_kwargs["data_dir"] = str(data_dir)
        dict_dir = self.model_dir / "dict"
        if dict_dir.is_dir():
            kokoro_kwargs["dict_dir"] = str(dict_dir)

        try:
            cfg = sherpa_onnx.OfflineTtsConfig(
                model=sherpa_onnx.OfflineTtsModelConfig(
                    kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(**kokoro_kwargs),
                    num_threads=self.num_threads,
                    debug=False,
                    provider="cpu",
                ),
                max_num_sentences=1,
            )
            self._tts = sherpa_onnx.OfflineTts(cfg)
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            hint = ""
            if "API version" in msg or "1.17.1" in msg:
                hint = (
                    f"\n提示：检测到 Windows System32 旧版 onnxruntime.dll 冲突"
                    f"（预加载结果={preloaded}）。请确认已离线安装匹配的 sherpa-onnx-core "
                    "或确保 .venv 内 onnxruntime/capi/onnxruntime.dll 版本 >= 1.22。"
                )
            raise TTSBackendUnavailableError(
                f"加载 sherpa-onnx Kokoro 模型失败: {msg}{hint}"
            ) from exc

        self._num_speakers = max(1, int(getattr(self._tts, "num_speakers", 1)))
        self._name_to_sid = self._build_speaker_name_map(self._tts)

    def resolve_sid(self, voice: str) -> int:
        """
        将 cast.json 中的 voice 字符串解析为合法的整数 speaker id：
          - "sid:12"      -> 12
          - "name:zf_001" -> 按名称表查
          - 无前缀         -> 先按名称查，再按纯数字查
          - 越界或无法识别 -> 降级 default_sid 并打告警日志
        """
        raw = (voice or "").strip()
        if not raw:
            return self.default_sid

        lower = raw.lower()
        if lower.startswith("sid:"):
            val_str = raw[4:].strip()
            if val_str.isdigit():
                sid = int(val_str)
                if 0 <= sid < self._num_speakers:
                    return sid
            self._log(
                f"[sherpa_kokoro] 无效或越界 sid={raw!r}（有效范围 0..{self._num_speakers - 1}），"
                f"降级使用 sid={self.default_sid}"
            )
            return self.default_sid

        if lower.startswith("name:"):
            key = raw[5:].strip().lower()
            if key in self._name_to_sid:
                return self._name_to_sid[key]
            self._log(
                f"[sherpa_kokoro] 未找到音色名 {raw!r}，降级使用 sid={self.default_sid}"
            )
            return self.default_sid

        # 无前缀：优先按名称查，其次按纯整数查
        if lower in self._name_to_sid:
            return self._name_to_sid[lower]
        if raw.isdigit():
            sid = int(raw)
            if 0 <= sid < self._num_speakers:
                return sid

        self._log(
            f"[sherpa_kokoro] 未知 voice={raw!r}，降级使用 sid={self.default_sid}"
        )
        return self.default_sid

    def synthesize(
        self,
        text: str,
        voice: str,
        speed: float = 1.0,
        *,
        emotion: str | None = None,
        style: str | None = None,
        ref_audio: str | None = None,
        pitch: str | None = None,
    ) -> AudioData:
        if ref_audio:
            self._log("[sherpa_kokoro] 当前后端不支持参考音频，ref_audio 已忽略")
        cleaned = text.strip()
        if not cleaned:
            return AudioData(b"", TARGET_SAMPLE_RATE, TARGET_CHANNELS, TARGET_SAMPLE_WIDTH)

        self._ensure_loaded()
        sid = self.resolve_sid(voice)
        safe_speed = max(0.5, min(2.0, float(speed)))

        try:
            generated = self._tts.generate(cleaned, sid=sid, speed=safe_speed)
            samples = getattr(generated, "samples", None)
            sample_rate = int(getattr(generated, "sample_rate", TARGET_SAMPLE_RATE))
            if samples is None:
                raise TTSError("sherpa-onnx 返回空音频对象")
            pcm_bytes = _float_samples_to_pcm16(samples)
        except TTSError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise TTSError(f"sherpa-onnx 合成失败 (voice={voice}, sid={sid}): {exc}") from exc

        return AudioData(
            pcm_bytes=pcm_bytes,
            sample_rate=sample_rate,
            channels=TARGET_CHANNELS,
            sample_width=TARGET_SAMPLE_WIDTH,
        )
