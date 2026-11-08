"""分批复核、校验提案，并在主智能体检查后合入现有打标网页。仅使用标准库。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

TAGS = {"夹空/没夹住", "夹爪位置偏", "行程不足", "接触或穿模异常", "掉落", "放错位置",
        "初始状态不对", "仿真动作不像真机", "真机本身失败", "其他"}
KINDS = {"shift", "joint", "grip", "bump", "init", "cake", "bread", "timing", "other"}
VERDICTS = {"ok", "fix", "drop", "unsure"}
MEDIA_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".mp4"}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return datetime.now(ZoneInfo("Asia/Singapore")).isoformat(timespec="seconds")


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        json.dump(value, f, ensure_ascii=False, indent=1, allow_nan=False)
        f.write("\n")
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def text(value):
    return isinstance(value, str) and bool(value.strip())


def integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def evidence_file(run, value):
    need(text(value) and not Path(value).is_absolute(), f"证据必须为run内相对路径: {value}")
    p = (run / value).resolve()
    need(p.is_relative_to(run) and p.is_file(), f"证据缺失或逃逸run目录: {value}")
    return p


def plan(args):
    bundle, out = args.bundle.resolve(), args.out.resolve()
    need(args.batch_size > 0, "batch-size必须为正数")
    need(not (out / "run.json").exists() and not (out / "batches").exists(), "out已有run.json或batches，拒绝覆盖既有分批")
    manifest = read(bundle / "manifest.json")
    labels = read(bundle / "labels.json")
    need(labels.get("schema") == "real2sim-review-labels-v1", "labels schema错误")
    clips = [c for c in manifest["clips"] if c["task"] == args.task]
    if args.clips:
        unknown = set(args.clips) - {c["clip"] for c in clips}
        need(not unknown, f"未知clip: {sorted(unknown)}")
        clips = [c for c in clips if c["clip"] in args.clips]
    clips = [c for c in clips if not labels["items"].get(f"{c['task']}/{c['clip']}", {}).get("verdict")]
    groups = defaultdict(list)
    for c in clips:
        risk = 0 if c.get("replay_mismatch") else {None: 1, "B2": 2, "B1": 3, "A": 4}.get(c.get("level"), 1)
        groups[(risk, c["task_index"])].append(c)
    batches = []
    for group in sorted(groups):
        ordered = sorted(groups[group], key=lambda c: c["real_episode"])
        for start in range(0, len(ordered), args.batch_size):
            part = ordered[start:start + args.batch_size]
            name = f"batch_{len(batches) + 1:03d}"
            batches.append(name)
            write(out / "batches" / f"{name}.json", {"batch": name, "task": args.task,
                  "assigned_keys": [f"{c['task']}/{c['clip']}" for c in part], "clips": part})
    write(out / "run.json", {"schema": "real2sim-review-run-v1", "created": now(),
          "bundle": str(bundle), "task": args.task, "manifest_sha256": digest(bundle / "manifest.json"),
          "labels_baseline": labels, "batches": batches})
    print(json.dumps({"run": str(out), "clips": len(clips), "batches": len(batches)}, ensure_ascii=False))


def validate_fix(fix, clip):
    need(isinstance(fix, dict) and fix.get("kind") in KINDS and text(fix.get("note")), "修法需要有效kind和note")
    kind = fix["kind"]
    lo, hi = clip["span"]
    if kind not in {"init", "cake", "bread"}:
        a, b = fix.get("from"), fix.get("to")
        need(integer(a) and integer(b) and lo <= a <= b <= hi, "修法帧区间必须在真实span内")
    required = {"shift": ["dx", "dy", "dz"], "joint": ["deg"], "grip": ["pct"], "bump": ["mm"],
                "init": ["value"], "cake": ["dx", "dy", "yaw"], "bread": ["along", "across"]}.get(kind, [])
    for field in required:
        v = fix.get(field)
        need(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v), f"修法缺少有限数值{field}")
    if kind == "shift":
        need(fix.get("frame") in {"world", "wrist"}, "shift需要world或wrist坐标系")
    if kind == "joint":
        need(fix.get("joint") in {"shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"}, "未知关节")
    if kind == "grip":
        need(fix.get("mode") in {"set", "add"}, "grip需要set或add")
        if fix["mode"] == "set":
            need(0 <= fix["pct"] <= 100, "grip开度必须在0–100")
    if kind == "init":
        need(clip["task"] == "microwave" and fix.get("field") in {"door_deg", "drawer_mm", "knob_deg"}, "机构初值字段不适用")
    if kind == "cake":
        need(clip["task"] == "microwave", "cake修法只适用微波炉")
    if kind == "bread":
        need(clip["task"] == "toaster_v2" and fix.get("bread") in {"left", "right"}, "面包修法对象无效")
    if kind == "timing":
        need(fix.get("what") in {"cut", "hold", "slow"}, "未知时段修法")


def checked(args):
    run = args.run.resolve()
    meta = read(run / "run.json")
    bundle = Path(meta["bundle"])
    need(digest(bundle / "manifest.json") == meta["manifest_sha256"], "manifest已变化，需重新分批")
    proposal = read(args.proposal)
    need(proposal.get("schema") == "real2sim-review-proposals-v1", "proposal schema错误")
    batch = proposal.get("batch")
    need(batch in meta["batches"], "未知批次")
    assignment = read(run / "batches" / f"{batch}.json")
    clips = {f"{c['task']}/{c['clip']}": c for c in read(bundle / "manifest.json")["clips"]}
    items = proposal.get("items")
    expected = set(assignment["assigned_keys"])
    selected = getattr(args, "keys", None)
    if selected:
        need(set(selected) <= expected, "指定条目不属于本批次")
        expected = set(selected)
    need(isinstance(items, dict) and set(items) == expected, "提案必须完整且仅覆盖本批次或显式指定条目")
    for key, item in items.items():
        c = clips[key]
        need(c["task"] == meta["task"], f"{key}: 任务不属于本run")
        for field in ("task", "clip", "real_dataset", "real_episode", "level"):
            need(field in item and item[field] == c[field], f"{key}: {field}与manifest不一致")
        need(item.get("auto_labels") == c["labels"], f"{key}: auto_labels不一致")
        need(item.get("verdict") in VERDICTS and text(item.get("note")), f"{key}: 缺少有效判定或说明")
        tags = item.get("tags")
        need(isinstance(tags, list) and all(t in TAGS for t in tags), f"{key}: 无效标签")
        fixes = item.get("fixes")
        need(isinstance(fixes, list), f"{key}: fixes必须为列表")
        need(item["verdict"] != "fix" or bool(fixes), f"{key}: 需修正必须给修法，未知量可用other说明")
        for fix in fixes:
            validate_fix(fix, c)
        ev = item.get("evidence")
        need(isinstance(ev, dict), f"{key}: 缺少证据")
        for field in ("real_outcome", "sim_outcome", "reason"):
            need(text(ev.get(field)), f"{key}: 缺少evidence.{field}")
        need(ev.get("confidence") in {"high", "medium", "low"}, f"{key}: 无效置信度")
        frames, files = ev.get("frames"), ev.get("files")
        need(isinstance(frames, list) and frames and all(integer(f) and c["span"][0] <= f <= c["span"][1] for f in frames), f"{key}: 证据帧无效")
        need(isinstance(files, list) and bool(files), f"{key}: 缺少证据文件")
        for file in files:
            evidence_file(run, file)
        need(any(Path(file).suffix.lower() in MEDIA_SUFFIXES for file in files), f"{key}: 证据至少需要一张图像或视频，不能只有指标")
    return run, meta, proposal


def check(args):
    _, _, proposal = checked(args)
    print(f"校验通过: {proposal['batch']}，{len(proposal['items'])}条")


def reference(run, ref):
    need(isinstance(ref, dict), "记录引用必须含path与sha256")
    path = evidence_file(run, ref.get("path"))
    need(digest(path) == ref.get("sha256"), f"引用哈希失配: {path.name}")
    return read(path)


def visual_record(run, ref, key, item, role, clip, bundle):
    record = reference(run, ref)
    need(record.get("schema") == "real2sim-review-visual-record-v2", f"{key}: 审图记录schema错误")
    need(record.get("key") == key and record.get("role") == role, f"{key}: 审图角色或条目错误")
    need(record.get("stage") == ("initial" if role == "A" else "visual_review"), f"{key}: 阶段错误")
    expected_model = "gpt-6.1-terra" if role == "A" else "gpt-6.1-sol"
    need(record.get("model") == expected_model and record.get("reasoning_effort") == "medium", f"{key}: 模型设置错误")
    agent = record.get("agent_id")
    need(text(agent) and agent != "parent", f"{key}: 缺少真实审图者身份")
    ledger = read(run / "dispatch.json")
    need(any(entry.get("key") == key and entry.get("role") == role and entry.get("agent_id") == agent
             and entry.get("record") == ref["path"] for entry in ledger["entries"]), f"{key}: 派单身份不匹配")
    fragment = reference(run, record.get("fragment"))
    need(fragment.get("schema") == "real2sim-review-proposals-v1" and
         set(fragment.get("items", {})) == {key} and fragment["items"][key] == item, f"{key}: 冻结片段与提案不一致")
    files = record.get("checked_files")
    need(isinstance(files, dict) and bool(files), f"{key}: 缺少实际查看文件及哈希")
    need(set(files) <= set(item["evidence"]["files"]), f"{key}: 审图文件不属于本条证据")
    for file, sha in files.items():
        path = evidence_file(run, file)
        need(digest(path) == sha, f"{key}: 审图证据哈希失配: {file}")
    extra = record.get("extra_checked_files", {})
    need(isinstance(extra, dict), f"{key}: 补充查看文件格式错误")
    for file, sha in extra.items():
        need(digest(evidence_file(run, file)) == sha, f"{key}: 补充审图证据哈希失配")
    need(any(Path(f).suffix.lower() in MEDIA_SUFFIXES for f in (files | extra)), f"{key}: 未查看媒体证据")
    evidence_hashes = record.get("evidence_sha256")
    need(isinstance(evidence_hashes, dict) and set(evidence_hashes) == set(item["evidence"]["files"]), f"{key}: 缺少完整证据哈希")
    for file, sha in evidence_hashes.items():
        need(digest(evidence_file(run, file)) == sha, f"{key}: 证据或索引哈希失配: {file}")
    inputs = record.get("input_sha256", {})
    need(inputs.get("manifest") == digest(bundle / "manifest.json") and
         inputs.get("video") == digest(bundle / clip["video"]), f"{key}: 输入版本哈希失配")
    coverage = record.get("coverage")
    need(isinstance(coverage, list) and bool(coverage), f"{key}: 缺少覆盖记录")
    for span in coverage:
        need(all(integer(span.get(f)) for f in ("video_start", "video_end", "real_start", "real_end")), f"{key}: 覆盖帧格式错误")
        need(0 <= span["video_start"] <= span["video_end"] < clip["frames"], f"{key}: 视频覆盖越界")
        lo, hi = clip["span"]
        need(lo <= span["real_start"] <= span["real_end"] <= hi, f"{key}: 真机覆盖越界")
    need(isinstance(record.get("findings"), list) and bool(record["findings"]), f"{key}: 缺少观察结论")
    need(record.get("checks_complete") is True and record.get("incomplete_checks") == [] and
         isinstance(record.get("unresolved_questions"), list), f"{key}: 检查尚未完成")
    if item["verdict"] == "ok":
        need(record["unresolved_questions"] == [], f"{key}: 可用结论仍有疑点")
    need(isinstance(record.get("handoffs"), list), f"{key}: 缺少交接链字段")
    segments = list(coverage)
    for handoff in record["handoffs"]:
        h = reference(run, handoff)
        need(isinstance(h.get("coverage"), list) and bool(h["coverage"]), f"{key}: 交接缺少覆盖")
        need(h.get("key") == key and text(h.get("agent_id")), f"{key}: 交接归属错误")
        need(any(entry.get("key") == key and entry.get("role") == role and entry.get("agent_id") == h["agent_id"] for entry in ledger["entries"]), f"{key}: 交接审图者未派单")
        segments.extend(h.get("coverage", []))
        for file, sha in h.get("checked_files", {}).items():
            need(digest(evidence_file(run, file)) == sha, f"{key}: 交接证据哈希失配")
    if role == "A":
        need(record.get("conclusion") == item["verdict"], f"{key}: 初审结论与提案不一致")
        ordered = sorted(segments, key=lambda x: x["video_start"])
        end = -1
        for span in ordered:
            need(all(integer(span.get(f)) for f in ("video_start", "video_end", "real_start", "real_end")), f"{key}: 交接覆盖帧无效")
            need(0 <= span["video_start"] <= span["video_end"] < clip["frames"], f"{key}: 交接覆盖越界")
            need(span["video_start"] <= end + 1, f"{key}: 全程覆盖存在缺口")
            end = max(end, span["video_end"])
        need(end == clip["frames"] - 1, f"{key}: 缺少退出或末尾BRIDGE覆盖")
    else:
        need(record.get("conclusion") in {"accept", "return"} and text(record.get("note")), f"{key}: 缺少复核意见")
    return record


def validate_v2(run, meta, proposal, decisions):
    bundle = Path(meta["bundle"])
    clips = {f"{c['task']}/{c['clip']}": c for c in read(bundle / "manifest.json")["clips"]}
    for key, decision in decisions.items():
        route = decision.get("route")
        need(route in {"a_ok", "a_then_b"}, f"{key}: 无效审核路由")
        a_refs, b_refs = decision.get("initial_reviews"), decision.get("visual_reviews")
        need(isinstance(a_refs, list) and bool(a_refs) and isinstance(b_refs, list), f"{key}: 缺少A/B审核引用")
        a_records = [visual_record(run, ref, key, proposal["items"][key], "A", clips[key], bundle) for ref in a_refs]
        if route == "a_ok":
            need(proposal["items"][key]["verdict"] == "ok" and b_refs == [], f"{key}: A直通必须ok且未调用B")
            need(decision.get("b_not_called") is True, f"{key}: 直通须明确未调用B")
        else:
            need(bool(b_refs), f"{key}: 缺少B独立复核")
            b_records = [visual_record(run, ref, key, proposal["items"][key], "B", clips[key], bundle) for ref in b_refs]
            need(not ({r["agent_id"] for r in a_records} & {r["agent_id"] for r in b_records}), f"{key}: A/B不能同人")
            if decision["decision"] == "accept":
                need(all(r["conclusion"] == "accept" for r in b_records), f"{key}: B退回不得合入")


def merge(args):
    run, meta, proposal = checked(args)
    review = read(args.review)
    need(review.get("schema") in {"real2sim-review-approvals-v1", "real2sim-review-approvals-v2"} and review.get("batch") == proposal["batch"], "审核schema或批次错误")
    need(review.get("proposal_sha256") == digest(args.proposal), "提案哈希与审核不一致，请主智能体重新检查")
    decisions = review.get("items")
    need(isinstance(decisions, dict) and set(decisions) == set(proposal["items"]), "审核必须覆盖所有提案条目")
    v2 = review["schema"] == "real2sim-review-approvals-v2"
    if v2:
        validate_v2(run, meta, proposal, decisions)
    accepted = {}
    for key, decision in decisions.items():
        need(decision.get("decision") in {"accept", "return"} and decision.get("reviewer") == "parent" and text(decision.get("note")), f"{key}: 缺少主智能体审核意见")
        if not v2:
            files = decision.get("checked_files")
            need(isinstance(files, list) and files, f"{key}: 缺少主智能体检查证据")
            need(set(files) <= set(proposal["items"][key]["evidence"]["files"]), f"{key}: checked_files必须引用提案证据")
            for file in files:
                evidence_file(run, file)
            need(any(Path(file).suffix.lower() in MEDIA_SUFFIXES for file in files), f"{key}: 主智能体必须检查至少一张图像或视频")
        if decision["decision"] == "accept":
            accepted[key] = proposal["items"][key] | {"updated": now(), "review": decision | {
                "proposal_sha256": digest(args.proposal), "run": str(run), "batch": proposal["batch"], "reviewed": now()}}
    labels_path = Path(meta["bundle"]) / "labels.json"
    # 哈希取自读入的同一份字节：读入之后、写回之前若被网页或另一次合入改过，下面的检查会拦下。
    raw = labels_path.read_bytes()
    read_hash = hashlib.sha256(raw).hexdigest()
    labels = json.loads(raw.decode("utf-8"))
    baseline = meta["labels_baseline"]["items"]
    for key in accepted:
        need(labels["items"].get(key) == baseline.get(key), f"{key}: 标注自分批后已被修改，拒绝覆盖")
    print(json.dumps({"apply": args.apply, "accepted": list(accepted),
                      "returned": [k for k in decisions if k not in accepted]}, ensure_ascii=False))
    if args.apply and accepted:
        backup = labels_path.parent / "backup" / ("labels_" + datetime.now(ZoneInfo("Asia/Singapore")).strftime("%Y%m%d_%H%M%S_%f") + "_workflow.json")
        backup.parent.mkdir(exist_ok=True)
        backup.write_bytes(raw)
        need(digest(labels_path) == read_hash, "读入后labels发生变化，请重试")
        labels["items"].update(accepted)
        labels["updated"] = now()
        write(labels_path, labels)
        print(f"已合入，备份: {backup}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("plan")
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--task", choices=["microwave", "toaster_v2"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=5)
    p.add_argument("--clips", nargs="+")
    for name in ("check", "merge"):
        p = commands.add_parser(name)
        p.add_argument("--run", type=Path, required=True)
        p.add_argument("--proposal", type=Path, required=True)
        p.add_argument("--keys", nargs="+", help="显式选取原批次的部分条目；提案必须恰好覆盖这些键")
        if name == "merge":
            p.add_argument("--review", type=Path, required=True)
            p.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    try:
        {"plan": plan, "check": check, "merge": merge}[args.command](args)
    except (ValueError, KeyError, TypeError, OSError) as err:
        parser.exit(1, f"错误: {err}\n")


if __name__ == "__main__":
    main()
