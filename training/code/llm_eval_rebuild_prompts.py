"""
LLM 프롬프트 검증: 저장된 분석 결과(llm_eval/{src}/analysis)로 지금 코드의 프롬프트만 다시 만든다. GPU, 영상, Gemini를 쓰지 않는다.
측정값·구간·모델 결과는 그대로이고 프롬프트(session.llm_prompt, llm_prompt_compare)만 바뀌므로 프롬프트 버전끼리 공정하게 비교할 수 있다.

python code/llm_eval_rebuild_prompts.py --src val --dst val_v6
  -> llm_eval/val_v6/analysis/{user}.json, 이어서 llm_eval_gemini.py --split val_v6, llm_eval_score.py --split val_v6
"""

import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL_CODE = "/ceph_data/kms78299/model/code"
sys.path = [MODEL_CODE] + [p for p in sys.path if os.path.abspath(p or ".") != HERE]  # 서비스 코드(model/code)의 session_prompt를 쓴다


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="val")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--checkpoint_dir", default="/ceph_data/kms78299/model/checkpoints/final_audio6_R1_ens5")
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "llm_eval"))
    args = ap.parse_args()
    if args.dst == args.src:
        raise SystemExit("--dst는 --src와 달라야 함 (원래 결과를 덮어쓰지 않는다)")

    from session_prompt import build_session_prompt
    reference = json.load(open(os.path.join(args.checkpoint_dir, "stats_reference.json"), encoding="utf-8"))
    out = os.path.join(args.out_dir, args.dst, "analysis")
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.out_dir, args.src, "analysis", "*.json")))
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        r, q = d["result"], d["questions"]
        r["session"]["llm_prompt"] = build_session_prompt(r, q, reference)
        r["session"]["llm_prompt_compare"] = {"no_model": build_session_prompt(r, q, reference, model_info="none"),
                                              "model_output": build_session_prompt(r, q, reference, model_info="output_only")}
        d["rebuilt_from"] = args.src
        with open(os.path.join(out, os.path.basename(f)), "w", encoding="utf-8") as g:
            json.dump(d, g, ensure_ascii=False, default=float)
    print(f"{len(files)}명 프롬프트 재생성: {args.src} -> {out}")


if __name__ == "__main__":
    main()
