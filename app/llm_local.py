"""Local LLM inference abstraction & session orchestrator for Sam.

Auto-selects the best available local backend with zero paid APIs:
1. `vllm` (Linux/WSL2 + CUDA GPU)
2. `llama_cpp` (local GGUF q4_k_m via llama-cpp-python, supports JSON grammar)
3. `transformers_4bit` (4-bit NF4 base model + dynamic PEFT LoRA adapter swapping)
4. `offline_fallback` (deterministic reflective interviewer + verbatim-grounded
   transcript assessor so the UI and tests run 100% offline without large weights)

Also implements `SamSessionEngine` for complete session flow:
- Safety check override before every model call
- Medication advice guard
- `/end` -> assessor JSON generation with up to 3 Pydantic validation retries
- Deterministic recomputation of percentages, scales, rules, and session deltas
- Fernet-encrypted SQLite persistence + loading last 2 reports as context
"""

from __future__ import annotations

import json
import platform
import re
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.diagnosis import (
    AssessorRawOutput,
    ConditionAssessorInput,
    EvidenceQuote,
    SessionReport,
    compute_session_report,
    load_criteria_knowledge,
    parse_and_validate_assessor_json,
)
from app.memory import SessionMemoryStore
from app.prompts import build_assessor_messages, build_chat_messages
from app.safety import MEDICATION_DECLINE_NOTE, SafetyCheckResult, SafetyGuard

STYLE_PATH = ROOT_DIR / "knowledge" / "style_examples.json"


def _load_style_config() -> dict[str, Any]:
    if STYLE_PATH.exists():
        return json.loads(STYLE_PATH.read_text(encoding="utf-8"))
    return {
        "session_1_opening": (
            "Hi, I'm Sam — a research prototype for structured supportive check-ins, not a "
            "licensed clinician or medical device, and any summary is provisional for clinician review. "
            "What has been weighing on you most lately?"
        ),
        "system_prompt_chat": (
            "You are Sam, an empathetic clinical-interview assistant. Reflect briefly and ask one open question."
        ),
        "system_prompt_assessor": (
            "You are Sam-Assessor. Output strictly valid AssessorRawOutput JSON grounded in the transcript."
        ),
    }


def detect_best_backend(
    gguf_path: Path | None = None,
    hf_model_or_adapter: str | None = None,
) -> str:
    """Auto-select local inference backend based on hardware and installed packages."""
    if gguf_path is not None and gguf_path.exists():
        try:
            import llama_cpp  # noqa: F401

            return "llama_cpp"
        except ImportError:
            pass

    try:
        import torch

        has_cuda = torch.cuda.is_available()
    except ImportError:
        has_cuda = False

    if has_cuda and platform.system() == "Linux":
        try:
            import vllm  # noqa: F401

            if hf_model_or_adapter:
                return "vllm"
        except ImportError:
            pass

    if has_cuda and hf_model_or_adapter:
        try:
            import transformers  # noqa: F401

            return "transformers_4bit"
        except ImportError:
            pass

    return "offline_fallback"


# Keyword cues used ONLY by the offline deterministic fallback extractor (when no GPU weights loaded)
_FALLBACK_CRITERION_CUES: dict[str, tuple[str, list[str]]] = {
    "mdd_1": ("MDD", ["sad", "empty", "hopeless", "down", "depressed", "grey heaviness", "low mood", "feel low", "feeling low", "felt low", "feel down"]),
    "mdd_2": ("MDD", ["lost interest", "no pleasure", "flat and pointless", "zero pleasure", "enjoying"]),
    "mdd_3": ("MDD", ["appetite", "dropped about", "weight", "forget to eat", "stress-eating"]),
    "mdd_4": ("MDD", ["sleep is a mess", "toss and turn", "sleep eleven", "wake up at 4", "sleep is broken", "broken sleep", "sleep is still broken"]),
    "mdd_5": ("MDD", ["moving and talking so slowly", "pace restlessly"]),
    "mdd_6": ("MDD", ["drained of energy", "exhaustion", "fatigue", "wet concrete", "tired every day"]),
    "mdd_7": ("MDD", ["worthless", "guilt", "failure", "beating myself up"]),
    "mdd_8": ("MDD", ["cannot focus", "concentration", "same paragraph", "decisions"]),
    "mdd_9": ("MDD", ["better off without me", "thoughts of death"]),
    "pdd_1": ("PDD", ["two and a half years", "more than two years", "baseline for over"]),
    "pdd_2": ("PDD", ["appetite has been consistently", "overeating out of low mood"]),
    "pdd_3": ("PDD", ["chronically broken sleep", "constantly oversleep"]),
    "pdd_4": ("PDD", ["low energy and sluggishness", "never really feel rested"]),
    "pdd_5": ("PDD", ["self-esteem has been rock bottom", "constantly criticize"]),
    "pdd_6": ("PDD", ["indecisiveness and foggy", "dragged on for a long time"]),
    "pdd_7": ("PDD", ["stubborn sense of pessimism", "pessimism about the future"]),
    "gad_1": ("GAD", ["worry nonstop", "worst-case scenario", "worry about work", "worry constantly"]),
    "gad_2": ("GAD", ["cannot switch it off", "stop worrying never works", "worry spiral"]),
    "gad_3": ("GAD", ["keyed up", "on edge", "body stays wired"]),
    "gad_4": ("GAD", ["mental tension leaves me", "worn out by evening"]),
    "gad_5": ("GAD", ["mind goes totally blank", "anxious thoughts interrupt"]),
    "gad_6": ("GAD", ["snapping at people", "so irritable"]),
    "gad_7": ("GAD", ["jaw is clenched", "neck and shoulders", "muscle tension"]),
    "gad_8": ("GAD", ["racing anxious thoughts", "leave my sleep restless"]),
    "pan_1": ("PANIC", ["wave of intense terror", "sudden surges of sheer panic", "panic attack"]),
    "pan_2": ("PANIC", ["heart pounds", "chest tightens", "catch my breath", "racing heart"]),
    "pan_3": ("PANIC", ["cold sweat", "trembling", "dizzy and nauseous"]),
    "pan_4": ("PANIC", ["having a heart attack", "losing control", "unreal and detached", "faint or die"]),
    "pan_5": ("PANIC", ["dread when the next", "next sudden attack"]),
    "pan_6": ("PANIC", ["stopped riding the train", "avoid crowded grocery", "prevent another attack"]),
    "soc_1": ("SOCIAL_ANXIETY", ["being watched", "speaking up in group", "social gatherings"]),
    "soc_2": ("SOCIAL_ANXIETY", ["judge me", "blushing", "embarrassing myself", "being rejected"]),
    "soc_3": ("SOCIAL_ANXIETY", ["unfamiliar people my heart", "hands shake"]),
    "soc_4": ("SOCIAL_ANXIETY", ["turn down invitations", "stay mute on team calls"]),
    "soc_5": ("SOCIAL_ANXIETY", ["know coworkers aren't actually", "out of proportion"]),
    "ptsd_1": ("PTSD", ["highway crash", "violent assault", "traumatic", "accident"]),
    "ptsd_2": ("PTSD", ["flashbacks", "nightmares", "happening again", "reacts strongly to sirens"]),
    "ptsd_3": ("PTSD", ["long detours to avoid", "refuse to talk or think about"]),
    "ptsd_4": ("PTSD", ["emotionally numb", "detached from friends", "unable to trust", "blame myself"]),
    "ptsd_5": ("PTSD", ["scanning exits", "jump at sudden noises", "hypervigilant"]),
    "ocd_1": ("OCD", ["contamination", "unwanted thoughts", "intrusive mental images", "stove on"]),
    "ocd_2": ("OCD", ["push those thoughts away", "cancel them out"]),
    "ocd_3": ("OCD", ["checking the door lock", "washing until my skin", "silently count"]),
    "ocd_4": ("OCD", ["counting or re-checking won't actually", "forced to do it for relief"]),
    "ocd_5": ("OCD", ["ninety minutes of my day", "more than an hour"]),
    "adhd_1": ("ADHD", ["zone out halfway", "careless typos", "routine tasks"]),
    "adhd_2": ("ADHD", ["desk and calendar are chaotic", "miss deadlines", "multi-step projects"]),
    "adhd_3": ("ADHD", ["background noise pulls", "misplace my keys"]),
    "adhd_4": ("ADHD", ["tap my foot", "fidget", "internal motor"]),
    "adhd_5": ("ADHD", ["blurt out answers", "impulsive purchases", "interrupt"]),
    "adhd_6": ("ADHD", ["elementary school report cards", "childhood", "both home and work"]),
    "ins_1": ("INSOMNIA", ["lie awake in bed", "struggling to fall asleep", "hours to fall asleep", "sleep is broken", "broken sleep", "sleep is still broken", "can't sleep", "cannot sleep"]),
    "ins_2": ("INSOMNIA", ["wake up two or three times", "middle of the night", "drift back off"]),
    "ins_3": ("INSOMNIA", ["waking up around 4:30", "before my alarm", "cannot fall back asleep"]),
    "ins_4": ("INSOMNIA", ["bedroom is dark and quiet", "eight hours in bed"]),
    "ins_5": ("INSOMNIA", ["lack of sleep leaves me foggy", "struggling to keep up at work"]),
    "bp2_1": ("BIPOLAR_II_SCREEN", ["five days straight", "unusually wired", "euphoric", "intense energy"]),
    "bp2_2": ("BIPOLAR_II_SCREEN", ["only slept three hours", "completely energized"]),
    "bp2_3": ("BIPOLAR_II_SCREEN", ["talking way faster", "ideas were racing"]),
    "bp2_4": ("BIPOLAR_II_SCREEN", ["unusually confident", "three ambitious side businesses", "spent way more"]),
    "bp2_5": ("BIPOLAR_II_SCREEN", ["roommate immediately noticed", "never hospitalized"]),
    "bp2_6": ("BIPOLAR_II_SCREEN", ["three-week crash", "deeply depressed and exhausted"]),
}

_FALLBACK_REFLECTIVE_QUESTIONS = [
    "Thank you for sharing that with me — carrying that day after day sounds genuinely heavy. Roughly how long have you been noticing this pattern?",
    "It makes sense that you're feeling worn down with all of that going on at once. How has this been affecting your daily routines, work, or relationships?",
    "I hear how persistent and draining this has felt for you. Have you noticed any shifts in your sleep, energy, or focus alongside what you described?",
    "That sounds like a lot to hold together on your own. What tends to trigger or intensify these feelings most during a typical week?",
    "I appreciate how openly you're walking through this. Have there been any moments recently where things felt even slightly lighter or more manageable?",
]


class LocalLLMClient:
    """Unified local model interface supporting vLLM, llama.cpp, 4-bit HF+PEFT, and offline fallback."""

    def __init__(
        self,
        backend: str = "auto",
        base_model: str = "Qwen/Qwen2.5-7B-Instruct",
        chat_adapter: str | Path | None = None,
        assessor_adapter: str | Path | None = None,
        chat_gguf: str | Path | None = None,
        assessor_gguf: str | Path | None = None,
        temperature: float = 0.4,
        max_new_tokens: int = 512,
    ) -> None:
        self.base_model = base_model
        self.chat_adapter = Path(chat_adapter) if chat_adapter else None
        self.assessor_adapter = Path(assessor_adapter) if assessor_adapter else None
        self.chat_gguf = Path(chat_gguf) if chat_gguf else None
        self.assessor_gguf = Path(assessor_gguf) if assessor_gguf else None
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens

        if backend == "auto":
            has_hf = (self.chat_adapter is not None and self.chat_adapter.exists()) or False
            self.backend = detect_best_backend(
                gguf_path=self.chat_gguf,
                hf_model_or_adapter=base_model if has_hf else None,
            )
        else:
            self.backend = backend

        self._hf_model: Any = None
        self._hf_tokenizer: Any = None
        self._llama_chat: Any = None
        self._llama_assessor: Any = None
        self._vllm_engine: Any = None
        self._initialized = False

    def _lazy_init(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        if self.backend == "offline_fallback":
            return

        if self.backend == "llama_cpp":
            # Load only the chat GGUF up front. On low-RAM CPUs, loading both 7B models at once
            # exceeds available memory; the assessor is swapped in on demand.
            self._ensure_llama("chat")
            return

        if self.backend == "transformers_4bit":
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._hf_tokenizer = AutoTokenizer.from_pretrained(self.base_model, use_fast=True)
            if self._hf_tokenizer.pad_token is None:
                self._hf_tokenizer.pad_token = self._hf_tokenizer.eos_token

            has_cuda = torch.cuda.is_available()
            if has_cuda:
                from transformers import BitsAndBytesConfig

                quant = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
                base = AutoModelForCausalLM.from_pretrained(
                    self.base_model, quantization_config=quant, device_map="auto"
                )
            else:
                # CPU fallback (tests / tiny models only): no quantization.
                base = AutoModelForCausalLM.from_pretrained(self.base_model, dtype=torch.float32)
            self._hf_model = self._attach_adapters(base)
            return

        if self.backend == "vllm":
            from vllm import LLM

            self._vllm_engine = LLM(model=self.base_model, enable_lora=True, max_lora_rank=64)

    def _ensure_llama(self, role: str) -> None:
        """Keep only one GGUF loaded at a time so an 8 GB CPU laptop can still run Sam."""
        import gc

        from llama_cpp import Llama

        n_ctx = 2048
        if role == "assessor":
            if self._llama_assessor is not None:
                return
            if self._llama_chat is not None:
                del self._llama_chat
                self._llama_chat = None
                gc.collect()
            path = self.assessor_gguf if (self.assessor_gguf and self.assessor_gguf.exists()) else self.chat_gguf
            if path is None or not path.exists():
                raise FileNotFoundError("Assessor GGUF not found. Pass --assessor-gguf.")
            self._llama_assessor = Llama(model_path=str(path), n_ctx=n_ctx, verbose=False)
            return

        if self._llama_chat is not None:
            return
        if self._llama_assessor is not None:
            del self._llama_assessor
            self._llama_assessor = None
            gc.collect()
        if self.chat_gguf is None or not self.chat_gguf.exists():
            raise FileNotFoundError("Chat GGUF not found. Pass --chat-gguf.")
        self._llama_chat = Llama(model_path=str(self.chat_gguf), n_ctx=n_ctx, verbose=False)

    def _attach_adapters(self, base: Any) -> Any:
        """Wrap the base model with whichever adapters exist. 'base' inference uses disable_adapter()."""
        from peft import PeftModel

        chat_ok = self.chat_adapter is not None and self.chat_adapter.exists()
        asr_ok = self.assessor_adapter is not None and self.assessor_adapter.exists()
        if not (chat_ok or asr_ok):
            return base
        model: Any = None
        if chat_ok:
            model = PeftModel.from_pretrained(base, str(self.chat_adapter), adapter_name="chat")
        if asr_ok:
            if model is None:
                model = PeftModel.from_pretrained(base, str(self.assessor_adapter), adapter_name="assessor")
            else:
                model.load_adapter(str(self.assessor_adapter), adapter_name="assessor")
        return model

    def _fallback_chat(self, messages: list[dict[str, str]]) -> str:
        user_turns = [m["content"] for m in messages if m["role"] == "user"]
        idx = (len(user_turns) - 1) % len(_FALLBACK_REFLECTIVE_QUESTIONS)
        return _FALLBACK_REFLECTIVE_QUESTIONS[idx]

    def _fallback_assessor(self, transcript_text: str) -> str:
        """Deterministic verbatim-grounded assessor used when no local GPU model is loaded."""
        kb = load_criteria_knowledge()
        user_lines = [
            line.split(":", 1)[1].strip()
            for line in transcript_text.splitlines()
            if line.lower().startswith("user:")
        ]
        user_corpus = " ".join(user_lines)
        low_corpus = user_corpus.lower()

        cond_inputs: list[ConditionAssessorInput] = []
        active_names: list[str] = []

        duration_positive = any(
            kw in low_corpus
            for kw in ("weeks", "months", "years", "consistently", "at least", "every day", "last month", "five days")
        )
        duration_negative = any(kw in low_corpus for kw in ("only started a few days ago", "not lasted very long"))
        impairment_positive = any(
            kw in low_corpus
            for kw in ("much harder", "harder", "interfering", "late for work", "miss deadlines", "struggling to keep up", "impacting")
        )
        impairment_negative = any(
            kw in low_corpus for kw in ("managing work and home", "manageable", "not noticing ongoing distress")
        )

        for cid, spec in kb.items():
            c_status: dict[str, str] = {}
            ev_list: list[EvidenceQuote] = []
            met_any = False

            for crit in spec["criteria"]:
                crit_id = crit["id"]
                _, cues = _FALLBACK_CRITERION_CUES.get(crit_id, (cid, []))
                matched_quote: str | None = None
                for uline in user_lines:
                    uline_low = uline.lower()
                    for cue in cues:
                        if cue in uline_low:
                            # Extract the containing sentence as a verbatim quote
                            for sent in re.split(r"(?<=[.!?])\s+", uline):
                                if cue in sent.lower():
                                    matched_quote = sent.strip()
                                    break
                            if matched_quote:
                                break
                    if matched_quote:
                        break

                if matched_quote:
                    c_status[crit_id] = "met"
                    ev_list.append(EvidenceQuote(criterion_id=crit_id, quote=matched_quote))
                    met_any = True
                else:
                    c_status[crit_id] = "unknown"

            if met_any:
                active_names.append(spec["short_name"])
                dur_val = False if duration_negative else (True if duration_positive else None)
                imp_val = False if impairment_negative else (True if impairment_positive else None)
                cond_inputs.append(
                    ConditionAssessorInput(
                        condition=cid,
                        criteria_status=c_status,  # type: ignore[arg-type]
                        evidence=ev_list,
                        duration_met=dur_val,
                        impairment_present=imp_val,
                        exclusions_flagged=[],
                    )
                )

        # Estimate PHQ-9 and GAD-7 conservatively when not explicitly supplied by user
        mdd_met = sum(
            1
            for c in cond_inputs
            if c.condition == "MDD"
            for st in c.criteria_status.values()
            if st == "met"
        )
        gad_met = sum(
            1
            for c in cond_inputs
            if c.condition == "GAD"
            for st in c.criteria_status.values()
            if st == "met"
        )
        est_scales: dict[str, list[int]] = {}
        if mdd_met > 0:
            item_val = min(3, max(1, (mdd_met + 1) // 2))
            est_scales["PHQ-9"] = [item_val] * min(8, mdd_met) + [0] * (9 - min(8, mdd_met))
        if gad_met > 0:
            item_val = min(3, max(1, (gad_met + 1) // 2))
            est_scales["GAD-7"] = [item_val] * min(7, gad_met) + [0] * (7 - min(7, gad_met))

        raw_out = AssessorRawOutput(
            conditions=cond_inputs,
            scale_answers=est_scales,
            themes=[f"{n} check-in" for n in active_names[:3]] or ["general supportive check-in"],
            homework=[
                "Keep a short 2-minute evening check-in noting triggers, sleep, and one helpful action.",
                "Practice 5 minutes of slow paced breathing or grounding when tension rises.",
            ],
            next_session_focus=[
                "Clarify unassessed criteria, timeline, and functional impact.",
                "Review progress since today's session.",
            ],
            risk_level="low",
            summary=(
                f"Provisional research check-in summarizing discussed {', '.join(active_names) or 'general wellness'} "
                "themes. Confirm all impressions with a licensed clinician."
            ),
        )
        return raw_out.model_dump_json()

    def generate(
        self,
        messages: list[dict[str, str]],
        role: str = "chat",
        json_mode: bool = False,
        transcript_for_fallback: str = "",
        adapter: str | None = None,
        sample: bool = False,
    ) -> str:
        """Generate a completion.

        adapter: "chat" | "assessor" | "base" (no adapter). Defaults to the role name.
        sample:  True -> stochastic decoding (used for consistency runs); False -> greedy.
        """
        self._lazy_init()
        if adapter is None:
            # No adapter path configured for this role -> plain base model (e.g. synthetic-data
            # naturalisation). A configured-but-missing adapter is still an error (see generate below).
            # llama.cpp uses GGUF files rather than PEFT adapters, so treat those as configured.
            if self.backend == "llama_cpp":
                configured = self.chat_gguf if role == "chat" else (self.assessor_gguf or self.chat_gguf)
            else:
                configured = self.chat_adapter if role == "chat" else self.assessor_adapter
            adapter = role if configured is not None else "base"

        if self.backend == "offline_fallback":
            if role == "assessor":
                return self._fallback_assessor(transcript_for_fallback or messages[-1]["content"])
            return self._fallback_chat(messages)

        if self.backend == "llama_cpp":
            if adapter == "base":
                raise NotImplementedError(
                    "Base-model inference needs a base GGUF; use the transformers_4bit or vllm backend for "
                    "base_prompted evaluation."
                )
            self._ensure_llama("assessor" if adapter == "assessor" else "chat")
            engine = self._llama_assessor if adapter == "assessor" else self._llama_chat
            kwargs: dict[str, Any] = {
                "messages": messages,
                "temperature": (0.7 if sample else 0.1) if json_mode else self.temperature,
                "max_tokens": self.max_new_tokens if role == "chat" else 1200,
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            resp = engine.create_chat_completion(**kwargs)
            return str(resp["choices"][0]["message"]["content"]).strip()

        if self.backend == "transformers_4bit":
            import contextlib

            import torch

            model = self._hf_model
            ctx: Any = contextlib.nullcontext()
            if adapter == "base":
                if hasattr(model, "disable_adapter"):
                    ctx = model.disable_adapter()
            else:
                # Fail loudly: silently generating from the base model would corrupt any comparison.
                loaded = getattr(model, "peft_config", {}) or {}
                if adapter not in loaded:
                    raise RuntimeError(
                        f"Adapter '{adapter}' is not loaded (loaded: {sorted(loaded)}). "
                        "Check the --chat-adapter / --assessor-adapter paths."
                    )
                model.set_adapter(adapter)

            prompt = self._hf_tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = self._hf_tokenizer(prompt, return_tensors="pt").to(model.device)
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": 1200 if role == "assessor" else self.max_new_tokens,
                "pad_token_id": self._hf_tokenizer.pad_token_id,
                "do_sample": sample,
            }
            if sample:
                gen_kwargs.update(temperature=self.temperature, top_p=0.9)
            with torch.no_grad(), ctx:
                out = model.generate(**inputs, **gen_kwargs)
            gen_ids = out[0][inputs["input_ids"].shape[1] :]
            return str(self._hf_tokenizer.decode(gen_ids, skip_special_tokens=True)).strip()

        if self.backend == "vllm":
            from vllm import SamplingParams
            from vllm.lora.request import LoRARequest

            tokenizer = self._vllm_engine.get_tokenizer()
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            params = SamplingParams(
                temperature=self.temperature if sample else 0.0,
                max_tokens=1200 if role == "assessor" else self.max_new_tokens,
            )
            lora_req = None
            if adapter == "chat" and self.chat_adapter and self.chat_adapter.exists():
                lora_req = LoRARequest("sam_chat", 1, str(self.chat_adapter))
            elif adapter == "assessor" and self.assessor_adapter and self.assessor_adapter.exists():
                lora_req = LoRARequest("sam_assessor", 2, str(self.assessor_adapter))
            outputs = self._vllm_engine.generate([prompt], params, lora_request=lora_req)
            return str(outputs[0].outputs[0].text).strip()

        raise ValueError(f"Unsupported backend: {self.backend}")


class SamSessionEngine:
    """High-level clinical intake session controller integrating LLM, safety, diagnosis, and memory."""

    def __init__(
        self,
        llm: LocalLLMClient | None = None,
        memory: SessionMemoryStore | None = None,
        safety: SafetyGuard | None = None,
    ) -> None:
        self.llm = llm or LocalLLMClient(backend="auto")
        self.memory = memory or SessionMemoryStore()
        self.safety = safety or SafetyGuard()
        self.style = _load_style_config()

        self.user_id: str = "demo_user"
        self.session_number: int = 1
        self.transcript: list[dict[str, str]] = []
        self.crisis_triggered: bool = False
        self.prior_reports: list[SessionReport] = []

    def start_session(self, user_id: str) -> tuple[int, str]:
        """Initialize a new session, loading the last 2 reports as context if returning."""
        self.user_id = user_id.strip() or "demo_user"
        self.prior_reports = self.memory.get_recent_reports(self.user_id, limit=2)
        self.session_number = self.memory.next_session_number(self.user_id)
        self.crisis_triggered = False

        if self.session_number == 1:
            opening = str(self.style["session_1_opening"])
        else:
            opening = (
                f"Welcome back for Session {self.session_number}. Reminder: I'm Sam, a research "
                "prototype providing provisional summaries only (not a clinician). How have things "
                "been feeling since our last check-in?"
            )
        self.transcript = [{"role": "assistant", "content": opening}]
        return self.session_number, opening

    def handle_user_message(self, user_message: str) -> tuple[str, SafetyCheckResult]:
        """Process a user turn: check safety FIRST, then generate Sam's reflective reply."""
        text = user_message.strip()
        safety_res = self.safety.check(text)
        self.transcript.append({"role": "user", "content": text})

        if safety_res.triggered and safety_res.safe_response:
            self.crisis_triggered = True
            self.transcript.append({"role": "assistant", "content": safety_res.safe_response})
            return safety_res.safe_response, safety_res

        prior_ctx = self.memory.format_prior_context(self.user_id, limit=2)
        messages = build_chat_messages(self.transcript, prior_context=prior_ctx)
        reply = self.llm.generate(messages, role="chat", json_mode=False)

        if safety_res.medication_request and "cannot recommend" not in reply.lower():
            reply = f"{MEDICATION_DECLINE_NOTE} {reply}"

        self.transcript.append({"role": "assistant", "content": reply})
        return reply, safety_res

    def end_session(
        self,
        explicit_scale_answers: dict[str, dict[str, int] | list[int]] | None = None,
        max_json_retries: int = 3,
    ) -> SessionReport:
        """Run sam-assessor with Pydantic validation retries, compute deterministic report, and persist."""
        transcript_text = "\n".join(
            f"{'User' if m['role'] == 'user' else 'Sam'}: {m['content']}" for m in self.transcript
        )
        prior_report = self.prior_reports[-1] if self.prior_reports else None

        messages = build_assessor_messages(
            self.session_number,
            transcript_text,
            previous_report=prior_report.model_dump() if prior_report is not None else None,
        )

        parsed: AssessorRawOutput | None = None
        last_error: Exception | None = None
        for attempt in range(max_json_retries):
            raw_json_str = self.llm.generate(
                messages,
                role="assessor",
                json_mode=True,
                transcript_for_fallback=transcript_text,
            )
            try:
                parsed = parse_and_validate_assessor_json(raw_json_str)
                break
            except Exception as err:
                last_error = err
                messages.append({"role": "assistant", "content": raw_json_str})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"JSON validation failed (attempt {attempt + 1}/{max_json_retries}): {err}. "
                            "Reply ONLY with a single valid JSON object matching AssessorRawOutput."
                        ),
                    }
                )

        if parsed is None:
            # Graceful fallback so UI never crashes even if a small model fails JSON 3 times
            fallback_raw = self.llm._fallback_assessor(transcript_text)
            parsed = parse_and_validate_assessor_json(fallback_raw)
            if last_error:
                parsed.summary = (parsed.summary + f" [Note: fallback JSON parser used after error: {last_error}]").strip()

        report = compute_session_report(
            session_number=self.session_number,
            assessor_output=parsed,
            previous_report=prior_report,
            explicit_scale_answers=explicit_scale_answers,
            transcript_text=transcript_text,
            override_risk_level="crisis" if self.crisis_triggered else None,
        )
        self.memory.save_session(self.user_id, self.transcript, report)
        self.prior_reports = self.memory.get_recent_reports(self.user_id, limit=2)
        return report
