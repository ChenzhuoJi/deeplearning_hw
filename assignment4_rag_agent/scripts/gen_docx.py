# -*- coding: utf-8 -*-
"""生成示例 DOCX 文档《实验室服务器使用规范.docx》。

在服务器上运行（需要 python-docx）：
    /data/deeplearning_hw/venv/bin/python scripts/gen_docx.py
"""
from pathlib import Path
from docx import Document
from docx.shared import Pt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "实验室服务器使用规范.docx"

SECTIONS = [
    ("一、适用范围与账号管理", [
        "本规范适用于深度学习上机课程共享推理服务器（主机名 ubuntu-Super-Server，内网地址 10.40.13.232，登录用户 ubuntu）。服务器配备 2 块 NVIDIA A100 40GB 显卡，其中 GPU0 由管理员保留并运行其他任务，任何同学不得占用、干扰 GPU0；GPU1（A100-PCIE-40GB）供课程作业共享使用，Ollama 服务固定绑定在 GPU1 上，端口 11434。",
        "每位同学使用本人学号对应的账号登录，禁止转借账号或多人共用同一账号。所有课程作业项目统一放在 /data/deeplearning_hw/projects/ 下，作业4 的目录为 /data/deeplearning_hw/projects/assignment4_rag_agent。",
    ]),
    ("二、机时配额与计费规则", [
        "1. 免费配额：每人每周享有 24 GPU 小时的免费机时，配额在每周一 10:00 重置。",
        "2. 超额计费：超出每周免费配额的部分，按 4 元 / GPU·小时的单价从导师项目经费中扣除；单月超额费用累计达到 200 元时，将被暂停使用，需提交书面说明并经导师确认后方可恢复。",
        "3. 夜间优惠：每日 22:00 至次日 08:00 期间使用的机时按 50% 折算，即实际运行 1 小时只计 0.5 机时，跨时段任务按分钟分段分别计入白天与夜间。",
        "4. 计费示例：某同学本周在白天时段使用 GPU1 共 16 机时，周三 22:00 至周四 02:00 连续使用 4 小时，折算为 4 × 0.5 = 2 机时，本周合计 18 机时，未超出 24 机时免费配额，无需付费。若某周折算后合计 27 机时，则超出 27 − 24 = 3 机时，需支付 3 × 4 = 12 元。",
    ]),
    ("三、机时统计与使用报表", [
        "1. 每位同学须在每周五 18:00 前在学习通“服务器使用报表”板块提交不超过 200 字的使用摘要，说明本周任务、使用时段与结果；连续两周未提交者暂停机时 3 天。",
        "2. 严禁空占 GPU：没有实际计算任务却让进程占用显存超过 30 分钟，视为空占。首次发现给予警告，累计两次暂停机时 7 天。",
        "3. 推理服务应通过 tmux 后台运行并独占会话（作业2 使用 a2、作业3 使用 a3、作业4 使用 a4），不得操作他人的 tmux 会话；Ollama 由管理员统一维护，任何人不得停止或重启。",
    ]),
    ("四、数据存放与磁盘规范", [
        "1. 所有数据、虚拟环境、日志均放在 /data/deeplearning_hw/ 下：项目目录为 /data/deeplearning_hw/projects/，模型目录为 /data/deeplearning_hw/ollama_models，日志目录为 /data/deeplearning_hw/logs。",
        "2. 系统盘 / 剩余空间仅约 4GB，禁止在 /、/tmp 或用户主目录写入超过 100MB 的文件，pip 缓存放 /data 下。",
        "3. 单个文件大小不得超过 2GB，单个项目目录总大小不得超过 50GB；数据集自动备份保留 30 天，超过 90 天的模型 checkpoint 由管理员定期清理，请自行保留必要副本。",
    ]),
    ("五、临时扩容申请", [
        "因实验需要超出每周免费配额时，须至少提前 24 小时在学习通提交临时扩容申请，写明起止时间、使用的 GPU 编号与预计机时；申请经导师签字确认后生效，单次扩容最长 72 小时，每人每月最多申请 2 次。",
    ]),
    ("六、违规处理", [
        "1. 首次违规给予书面警告；第二次违规暂停账号 7 天。",
        "2. 占用 GPU0、干扰他人任务或造成他人数据丢失的，须提交事故报告，并取消本学期评优资格；情节严重的按课程管理规定处理。",
        "3. 禁止在服务器上运行与课程无关的任务（包括挖矿、长时间游戏渲染、对外提供公共推理服务等）。",
    ]),
    ("七、故障报修与联系方式", [
        "管理员值班时间为工作日 9:00–18:00。紧急故障请在学习通“服务器报修”板块留言，并附上 tmux 会话名、命令与日志路径，课程助教会在 4 小时内响应。",
    ]),
]


def main():
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "SimSun"
    style.font.size = Pt(11)

    doc.add_heading("实验室 GPU 服务器使用规范", level=0)
    p = doc.add_paragraph("课程组 · 2026 年修订版 · 适用于作业2、作业3、作业4 及课程内其他上机任务")
    p.runs[0].italic = True

    for heading, paras in SECTIONS:
        doc.add_heading(heading, level=1)
        for text in paras:
            doc.add_paragraph(text)

    # 一张汇总表，便于文档加载器测试表格提取
    doc.add_heading("附表：关键参数速查", level=1)
    rows = [
        ("项目", "数值", "说明"),
        ("每周免费机时", "24 GPU 小时", "每周一 10:00 重置"),
        ("超额单价", "4 元 / GPU·小时", "从导师项目经费扣除"),
        ("夜间优惠时段", "22:00 至次日 08:00", "按 50% 折算机时"),
        ("单文件大小上限", "2GB", "项目目录总量上限 50GB"),
        ("备份保留期", "30 天", "checkpoint 超过 90 天清理"),
        ("临时扩容最长时长", "72 小时", "需提前 24 小时申请"),
    ]
    table = doc.add_table(rows=len(rows), cols=3)
    table.style = "Table Grid"
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            table.cell(i, j).text = val

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT))
    print(f"written: {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
