"""CPU-only checks for the multi-GPU and long-context config handling in train_lora.py.
Stubs torch/transformers/peft/datasets so it runs anywhere:  python test_distributed_config.py"""
import sys, types, os
def stub(name, **attrs):
    m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m; return m
class _Any:
    def __init__(self, *a, **k): self.a, self.k = a, k
    def __call__(self, *a, **k): return _Any(*a, **k)
torch = stub("torch", bfloat16="bf16", manual_seed=lambda s: None, tensor=lambda x: x); torch.cuda = types.SimpleNamespace(is_available=lambda: False)
stub("datasets", load_dataset=lambda *a, **k: None)
stub("peft", LoraConfig=_Any, get_peft_model=lambda m, c: m, prepare_model_for_kbit_training=lambda m: m)
stub("transformers", AutoModelForCausalLM=_Any, AutoTokenizer=_Any, BitsAndBytesConfig=_Any, Trainer=_Any, TrainingArguments=_Any)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_lora as t

# the shipped configs load and use only known keys
xl = t.load_config("config_xl.yaml"); assert xl.distributed == "fsdp" and xl.use_4bit is False
pl = t.load_config("config_pro_long.yaml"); assert pl.rope_scaling["rope_type"] == "yarn" and pl.rope_scaling["factor"] == 4.0 and pl.max_seq_len == 32768
base = t.load_config(None); assert base.distributed == "none" and base.rope_scaling is None

# fsdp arguments only appear when asked for, and wrap the configured block class
assert t.fsdp_args(base) == {}
xl.fsdp_layer_cls = "SomeDecoderLayer"
a = t.fsdp_args(xl); assert a["fsdp"] == "full_shard auto_wrap" and a["fsdp_config"]["transformer_layer_cls_to_wrap"] == ["SomeDecoderLayer"]

# unsafe combinations are refused before any model loads
def refused(cfg, text):
    try: t.build_model(cfg)
    except ValueError as e: assert text in str(e), str(e); return
    raise AssertionError("expected ValueError: " + text)
bad = t.load_config("config_xl.yaml"); bad.use_4bit = True; bad.fsdp_layer_cls = "X"; refused(bad, "use_4bit: false")
bad = t.load_config("config_xl.yaml"); bad.base_model = "org/model"; bad.fsdp_layer_cls = None; refused(bad, "fsdp_layer_cls")
bad = t.load_config("config_xl.yaml"); refused(bad, "placeholder")
bad = t.load_config(None); bad.distributed = "zero3"; refused(bad, "must be")

# long-context settings reach the model config
class MC:  max_position_embeddings = 4096
seen = {}
class FakeLM:
    @staticmethod
    def from_pretrained(name, **kw): seen.update(kw); return object()
t.transformers = None
sys.modules["transformers"].AutoModelForCausalLM = FakeLM
sys.modules["transformers"].AutoConfig = types.SimpleNamespace(from_pretrained=lambda n: MC())
t.load_base_model(pl, None)
assert seen["config"].rope_scaling == {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}
assert seen["config"].max_position_embeddings == 32768 and seen["device_map"] == "auto"
seen.clear(); t.load_base_model(xl, None)
assert "device_map" not in seen and seen["low_cpu_mem_usage"] is True and "config" not in seen
print("distributed/long-context config tests passed")
