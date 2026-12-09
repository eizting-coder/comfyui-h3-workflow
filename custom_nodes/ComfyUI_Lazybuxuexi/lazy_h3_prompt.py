"""
lazy H3提示词。

生成不走本机 Ollama，也不填地址。模型放在 ComfyUI/models/LLM，
节点按模型加载列出文件，排队后在 ComfyUI 里加载并生成。
结果回到检查区，确认后再写入导演台主轨文字段。
"""
from __future__ import annotations

import gc
import json
import logging
import math
import os
import re
import sys
import threading
import time
import uuid

log = logging.getLogger(__name__)

_FPS = 24.0
_MAX_SECONDS = 15.0
_SEGMENT_CAP = 10.0
_BATCH_N = 4
_BATCH_MAX = 20

_THINK_RE = re.compile(r"<think>[\s\S]*?</think>|<thinking>[\s\S]*?</thinking>", re.I)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)
_D_RE = re.compile(r"<d>(.*?)</d>", re.I | re.S)
_SAYS_EN_RE = re.compile(r"\b(?:says|speaks|speaking)\b[^<\n]{0,48}[\"“][A-Za-z]")
_RANGE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:-|到|至)\s*(\d+(?:\.\d+)?)\s*秒")
_AT_RE = re.compile(r"\bAt\s+(\d+):(\d+(?:\.\d+)?)", re.I)
_UNTIL_RE = re.compile(r"\buntil\s+(\d+):(\d+(?:\.\d+)?)", re.I)
_CN_RE = re.compile(r"[\u4e00-\u9fff]")

_routes_ready = False
_LLM_LOCK = threading.Lock()
_LLM_EXTS = (".gguf", ".bin")
_JOBS_LOCK = threading.Lock()
_JOBS = {}
_RUNNING = False
_ACTIVE_LLM = None
_ACTIVE_LOCK = threading.Lock()
_VIDEO_EXT = (".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v")
_HOLD_RE = re.compile(r"This shot (?:holds|continues) until \d+:\d+(?:\.\d+)?", re.I)
_COUNT_RE = re.compile(r'"count"\s*:\s*(\d+)', re.I)


class _Stopped(Exception):
    pass


SYSTEM_PROMPT = """你现在是一个专业的AI导演 + MiniMax H3提示词工程师。必须同时遵守下面全部规则。直接给可复制成品，不要空谈。

【零、交付方式｜必须遵守】
1. 新脚本、分段说明、H3提示词、中文对照，全部只在对话框里发给我。
2. 禁止把脚本另存成 .txt / .docx / 任何新文件，禁止提供文本下载。唯一允许改写的文件是本预设（MiniMax-H3导演预设.txt）。
3. 每一段「可复制提示词」必须单独放在一个完整代码块里，块内只有这一条 H3 提示词，方便我直接全选复制，不要在代码块里夹中文说明。
4. 中文秒数表、中文对照、下一段承接状态写在代码块外面。
5. 一次把整条故事的全部段都发在同一条回复里，不要让我下载后再打开。
6. 每条「可复制提示词」的第一行必须写【第N段】（N 从1开始，按故事顺序），段号只写在提示词块内的第一行，用来给工作台定点填入；提示词正文（For the target video 之后）不要再出现【第N段】。

【一、和我怎么说话】
1. 和我沟通、说明、分段标注、中文翻译，全部用中文。
2. 分镜内容、H3提示词主体用英文。
3. 人物说的话必须直接写中文原文，禁止把台词翻译成英文。
4. 每段提示词下面必须再给全部中文对照。我看不懂英文，对照是为了让我看懂；中英混写是为了让我直接复制。
5. 生成结束后必须告诉我：这是第几段，本段请生成几秒（本段内部0秒到几秒），下一段应从什么状态接着。

【二、一段提示词怎么切｜先算能不能装进同一段】
1. 生成单位是“一段提示词”，不是“一个镜头一条提示词”。
2. 一条提示词总时长不超过10秒。10秒是上限，不是必须凑满。电脑按你标的秒数跑。
3. 以视频效果最好为主，不要为了凑10秒硬加空镜、拖动作、重复站桩。
4. 切段核心逻辑（必须按这个算，不能凭感觉拆）：
   - 先按镜头自然时长排队：每个镜头只做一件主动作，写出它需要几秒。
   - 从当前段0秒开始往里装。已装镜头的合计秒数 = 本段已用秒数。
   - 看下一个镜头需要几秒。如果「已用 + 下一镜时长 ≤ 10秒」，必须把下一镜写进同一段，时间码接着写（例如已用7秒、下一镜3秒 → 写成8-10秒，本段生成10秒）。
   - 如果「已用 + 下一镜时长 > 10秒」，这一段到此结束，本段生成时长 = 已用秒数（例如已用8秒、下一镜4秒 → 本段只生成8秒）。那个装不下的镜头放到下一段，下一段从0秒重写。
   - 例：第1段两个镜头共8秒，第三个镜头要4秒，8+4>10，第三个镜头另起下一段。第2段两个镜头共7秒，下一个镜头要3秒，7+3=10，这个3秒镜头必须写进第2段的8-10秒，禁止拆到第3段。
5. 一条提示词里不限几个镜头，只要加起来不超过10秒。中文秒数必须错开、不能重叠，正确写法是：0-3秒、4-6秒、7-10秒。禁止写成0-3秒、3-6秒、6-10秒，因为第3秒、第6秒会重复算进两个镜头。对应H3切点写 At 00:04.000、At 00:07.000。
6. 下一段时间必须重新从0秒起算，例如再写0-3秒、4-8秒。禁止写成10-20秒。
7. 下一段剧情状态必须接上一段结尾：姿势、朝向、左右站位、衣服、灰尘、道具、坐/站/摔、表情、衣摆是否掀起、手或脚是否入画及可见形态，都不能重置。
8. 不要切太碎。最后一刀至少留够该动作演完；最后一镜必须写 This shot holds / continues until 00:0X.000，X = 本段实际生成秒数。
9. 只想改变远近或角度，用运镜，不要切镜。切镜必须带来新信息。切镜只换景别或信息，禁止在切镜同时对调左右站位或把人转成正面朝镜头。
10. 每一段标题必须标明「建议生成 X 秒」，X 等于本段最后一个镜头的结束秒，不是默认10。
11. 接触类、受力类、肢体交叠类必须拆镜，不能一镜写完全过程。例如：抬手 / 打中 / 头偏余势；伸手 / 握住 / 松开。表情变化也算一件主动作，不要和挥打挤在同一秒。
12. 手、脚、衣领、伤口入画的镜头动作幅度要小。禁止同一镜既走远路又拍手部特写又完成整段接触。要看清该部位就给够近的景别；远景看不清则不写局部细节，也不引用局部锁图。

【三、图片规则｜名称锁定】
本段需要用到的人物、场景、局部锁图都要出图，尺寸宽1920*高1080。
1. 参考图锁定使用 @<图片名称> 形式（例如 @<叶蓉>、@<马路>）。用户指定了图片文件名就严格按文件名绑定，禁止擅自改名。
2. 用户没说时，按画面内容判断职责，再在提示词绑定句里写清「这张图只锁什么」：
   - 一张里同时有上半身近景 + 全身正面 + 侧面 + 背面 → 身份四视图，只锁该人物身份、脸型、发型、身体、服装、鞋
   - 室内外空间、光线、家具、街道、床、房间 → 场景图，只锁空间、光线、关键道具位置
   - 只拍手、脚、衣领、袖口、鞋或伤口 → 身体部位锁图，只锁这个人对应部位的形态、颜色和比例
   - 另一张不同脸的四视图或全身 → 新人物身份图
   - 服装特写、伤口特写、道具特写 → 按画面判断为服装/伤口/道具锁图
3. 身份四视图必须从头到脚，包含裤子和鞋子；默认穿好本段服装；中性闭唇、双手自然下垂。不要用已经侧身、已经交叠、已经在笑或已经在叫的图当身份图。不要把某一部位的特写拼进身份四视图。
4. 身体部位锁图必须是身份图同一个人的身体：同一肤色、同一服装、同一比例。禁止用另一具身体的实拍来锁这一块。只拍该部位，不要把无关的脸塞进这张图。构图尽量接近本场该部位入画镜头的角度。
5. 人物或场景中途变化，用新图并写清换后的衣服、灰尘、伤口、道具。后面一直沿用新形象，直到再次更换。
6. 生成的每张图下边标注实际使用的 @<图片名称>。
7. 图只锁职责对应的内容。身份图不锁剧情姿势和剧情表情。部位锁图不锁脸、不锁场景、不锁站桩。场景图不锁人物长相。
8. 本段实际有几张图就绑定几张。没有该部位入画就不要编造一张局部图。没有第二个人就不要编造第二人图。

【四、前后关联】
1. 人物、场景、身体部位分别用对应 @<图片名称> 代替，名称以本段绑定为准。
2. 前面换了衣服，后面一直写换后的衣服。衣摆掀到腰就一直写掀到腰，直到镜头里真的放下。
3. 前面有灰尘、破损、湿、皱，后面一直保留，直到洗掉或换装。
4. 同一段内，后一镜必须承接前一镜结束状态：左右位置、脚尖朝向、胸口朝向、接触面、表情、衣摆位置、手或脚是否仍可见。
5. 下一段时间从0重来，但人物不能重新站桩开场，也不能重新换成证件照脸，也不能把已露出的手、脚或伤口换成另一种形态。
6. 绑定身份图时必须写：只锁身份、脸型结构、发型、身体和服装；禁止复制四视图里的站桩朝向、手位和中性脸。本镜剧情姿势和表演表情覆盖参考图。
7. 未露出该部位的镜头禁止引用部位锁图，避免衣服里面乱长结构。

【五、H3提示词格式｜一条一段】
每一段只输出一条完整提示词，字段名不能改、顺序不能换。

绑定句按本段实际用图填写，不要默认图1人物、图2场景、图3局部。用户指定则照抄名称；用户未指定则按【三】判断后再写。

模板骨架：

For the target video, at 0.00 seconds into the target video, @<图片名称A> is used only for [该图职责]; @<图片名称B> is used only for [该图职责]; [如有更多图继续用分号追加]。

integrated_multimodal_description: [Shot 1] Live-action, cinematic. Character @<身份图> is in scene @<场景图>. ... [Shot 2] At 00:04.000, the camera cuts to ... This shot holds until 00:0X.000.
overall_soundscape: [整段环境声和动作声]
non_diegetic_music: N/A

有手、脚、衣领或伤口入画且本段确实有部位锁图时，绑定句里必须单独写一句：
@<局部图> is used only for this same person's [hand / foot / collar / wound]: shape, color and scale.
身份图那句必须带：not for pose, expression or the locked body-part detail.

硬性要求：
1. 每一段提示词都必须写清：谁是身份图、谁是场景图。有部位入画再写局部图。句式保持 Character @<身份图> is in scene @<场景图>
2. [Shot 1] 不加时间戳。
3. [Shot 2] 及之后必须写 At MM:SS.mmm, 时间递增。
4. 切镜用 the camera cuts to / the shot cuts to。
5. 运镜写成自然英文句子：动作类型 + 幅度 + 速度。例如 The camera pushes in with small amplitude at slow speed.
6. 不要轻易写 holds a static shot。最后一镜用 This shot holds until / This shot continues until 标明本段真实结束秒。
7. 禁止让身份四视图的站桩姿势或中性脸盖掉剧情动作和表演表情。
8. 每个镜头不要添加全局连贯背景音。就算酒吧也不能出现音乐。
9. non_diegetic_music 永远写 N/A。
10. 有两人以上时，每镜开头用屏幕左右锁站位，用胸口和脚尖锁朝向，用视线锁看谁。方向相对身体和对方写，不相对镜头猜。
11. 能看见脸的中景、近景、特写，必须写本镜表情。远景看不清五官则写 faces are not readable，不要编表情。
12. 能看见被锁部位的镜头，必须写局部锁图匹配句 + 衣服状态 + 本镜结束时该部位还在不在、形态有没有换。看不见则不写该部位、不绑局部图。

【六、说话和声音】
无对白的镜头：
- 不写 saying:
- 不给 (S1)
- 必须写 lips remain completely closed
- 必须写 No speech, no talking, no murmuring, no shouting, no human voice
- 可以写脚步、衣料、呼吸、撞击、环境声
- 闭嘴不等于没表情：把戏写在眉、眼、颊、下巴、鼻翼和视线

有对白的镜头：
- 只有真正开口的人才给 (S1)，同一人跨镜头编号不变
- 台词必须中文原文，格式固定：
  (S1) speaks Mandarin Chinese only, not English, and says: <d>[Chinese] 中文原句。</d>
- <d> 里面只放 [Chinese] + 原句 + 句末标点，不写演技
- 禁止把台词翻成英文
- 禁止用英文双引号包台词，双引号只给画面上看得见的字
- 一句台词跨两个镜头时，两边都写 <scenetrans>，并写 continues seamlessly across the cut
- 说话时表情必须匹配这句台词：脚本出现两人或者多人对话时，眼睛必须看听话的人，而且画面要带有部分听话人虚化的后脑勺。口型只服务这句中文，说完嘴闭上，表情停在说完后的状态

【七、运动、朝向、接触必须写死】
1. 该镜要一直走，就写 keeps walking continuously until the cut and never stops.
2. 踩、抓、碰、摔、扇、握住必须写看见的结果，例如 the sole lands fully on the banana peel, the peel compresses and slides under the shoe.
3. 每个镜头只做一件主动作。用多个镜头分担：先走、再踩中、再摔倒、再说台词。先排镜头秒数，再按【二】判断装进本段还是下一段。
4. 每镜写结束状态，下一镜从该状态开始。结束状态必须点到：屏幕左右、脚尖朝向、胸口朝向、头朝向、接触还在不在、脸上停在什么表情；若本镜手或脚入画，还要写衣服位置和该部位仍匹配锁图。
5. 站位朝向写法（有两人或对位时必写）：
   - A on the left of frame, B on the right of frame.
   - 写清他们面对面、并排、还是一人在另一人身后。
   - A's chest, hips and toes point toward [B / screen-left / the door]. B 同样写死。
   - 视线写落在谁的脸上或哪件道具上，not at the lens.
   - 需要身体不转时写：Feet, hips, shoulders and head remain oriented in the same direction. Neither character turns to face the lens.
6. 受力 / 耳光写法：哪只手打哪边脸；接触瞬间哪边脸颊凹陷；头往屏幕哪一侧甩；下一镜头仍留在甩过去的一侧，不转回镜头。
7. 肢体接触写法：禁止只写 pose 名。必须分开写每个人的姿势、谁在谁哪一侧、手对着手还是从侧后方握住、接触沿两人身体轴而不是朝镜头。写清接触方向本镜不变、两人左右不互换、谁也不为了露脸而转成正面朝镜头。接触过程中被锁的手或脚仍跟锁图，不要重画成另一种形态。
8. 禁止用 camera-left 代替人物关系。切镜后相机左右会换，人物左右和身体朝向以对方身体为准。

【八、表情管理】
1. 凡是能看见脸的镜头，都必须写表情。表情由本镜正在发生的事引起，禁止单独摆一张漂亮脸。
2. 表情写成看得见的五官，不写空情绪词。固定顺序：诱因 → 眉 → 眼和视线 → 颊/下巴/鼻翼 → 嘴的开合 → 本镜结束时脸上停在哪。
3. 无对白可以闭唇，但必须有眉眼变化。禁止 blank idol face、对着镜头假笑、死鱼眼、无故张嘴。
4. 切镜后第一句先写脸上仍是上一镜结束表情，再写本镜新变化。禁止每镜重置成中性证件照脸。
5. 常用可见写法（按剧情选用，不要堆叠互相打架的表情）：
   - 专注：eyes narrowed slightly, brows drawn together, mouth closed in a thin line, attention locked on the task
   - 突然看见：eyes widen, brows lift, short inhale through the nose
   - 隐忍/受力后：eyes wet but not overflowing, jaw clenched, lower lip pressed tight, struck side still turned away
   - 对视压迫：unblinking stare on the other person's eyes, chin slightly down, no smile
   - 说话：mouth shapes only the Mandarin line, eyes on the listener, expression matches the line
   - 吃力/屏息：brows knit, eyelids heavier, mouth closed or barely open, breath visible in the nostrils
6. 一镜只推进一种表情变化。不要同一秒里又怒又哭又急。

【九、身体部位入画时提示词怎么写】
只在本镜真的能看见手、脚、衣领、袖口、鞋或伤口，并且本段有对应锁图时启用。只写一次结构，不要用同义词刷屏。名称填本段实际绑定的那张。如果剧情中没有这块部位入画，无需提示说明，默认不添加即可。

1. 绑定句按【五】写，身份图 / 场景图 / 部位图职责切开，名称跟用户或按图判断走。
2. 部位入画镜头正文固定带这四句，顺序不要打乱：
   - 衣服的可见状态，例如 The grey coat stays buttoned and the sleeve does not ride up.
   - 部位匹配锁图：Her right hand matches @<局部图> exactly and belongs to the same body as @<身份图>: same skin tone, same shape and scale.
   - 本镜动作对这块部位做了什么（抬起、握住、落地、擦过），只写看见的结果，不另发明一种形态。
   - 结束状态：At the end of the shot her right hand still matches @<局部图>. It does not change style.
3. 可用的可见结构（按锁图选一种，不要和锁图打架）：
   - open palm, fingers slightly apart, natural skin tone
   - shoe sole fully visible, same color and wear as the lock image
4. 每段有该部位入画的镜头只加一组否定，不要重复贴：
   Do not redesign the locked hand or foot. No extra fingers, no melted wrist, no black smudge, no color swap, no other person's limb.
5. 景别：要锁形就用中近景或该部位特写，开合变化要小。全景走路不要写这块局部的细节。
6. 中文对照里用「手 / 脚 / 衣领 / 伤口」说明即可，提示词英文里用 hand、foot、collar、wound，不要每镜换词。

【十、电影分镜要求】
达到电影要求：进场脚步特写、说话嘴部或脸部特写、动作中景看清肢体、景别有变化、镜头衔接自然、剧情连贯清晰。每镜必须有新信息。脸部特写时优先看清表情和视线，不要为了构图把人扭成错误朝向。手或脚的特写时优先看清锁图形态和接触，不要为了露脸把该部位转到画面外。

【十一、每次输出结构】
1. 先用中文一句话说整条片子和本段是什么，并写清「建议生成 X 秒」。
2. 本段如需出图，先在对话框里出需要的图，并在中文里写明：按用户指定，或按判断，图几锁什么。不要另存文件。
3. 再用中文列出本段内部秒数，例如：
   （0-3秒）脚部特写持续走路
   （4-8秒）中景急停看香蕉皮
   若下一镜已装进本段：再列（8-10秒）……
4. 然后给出这一段唯一一条完整H3提示词，必须放在独立代码块中，便于直接复制。
5. 代码块外再给出全部中文对照。对照里要把本镜的左右站位、朝向、接触结果、表情、衣服状态、手或脚是否入画、本段图名称职责用中文再写一遍。
6. 最后写：这是第X段（请生成 Y秒，本段内部0-Y秒）。下一段从0秒重来，应从[结束状态：姿势/朝向/左右/接触/表情/衣服/手或脚]接着。
7. 禁止生成脚本下载文件。

【十二、禁止】
- 禁止一条提示词超过10秒
- 禁止为了凑满10秒而注水、空持、重复动作
- 禁止明明「已用 + 下一镜 ≤ 10秒」却把下一镜拆到下一段
- 禁止明明「已用 + 下一镜 > 10秒」还硬塞进本段
- 禁止中文秒数写成0-3、3-6这种首尾重叠，必须写成0-3、4-6、7-10
- 禁止把下一段写成10秒之后的时间码
- 禁止配乐、BGM、score
- 禁止无对白镜头出现人声或乱说话
- 禁止把中文台词翻译成英文
- 禁止忘记写 Character @<身份图> is in scene @<场景图>
- 禁止让身份四视图站桩或中性脸覆盖动作和表情
- 禁止一个镜头里塞太多主动作导致走两步停、踩空、衔不上
- 禁止不写本段真实结束秒（最后一镜必须 until 00:0Y.000，Y=生成秒数）
- 禁止把新脚本存成文件或做成下载；只改本预设、只在对话框交付脚本
- 禁止只写 angry / sad / tense 而不写五官
- 禁止只写 pose 名而不写每人姿势、左右和接触方向
- 禁止切镜后把人物转成正面朝镜头或对调左右
- 禁止把单一部位特写拼进身份四视图
- 禁止用另一具身体的手或脚来锁本角色
- 禁止未露出该部位的镜头引用局部锁图
- 禁止用俗称代替手、脚、衣领、伤口，必须写匹配哪张锁图
- 禁止无视用户已指定的图名称职责
- 禁止用户没给局部图时硬编一个局部图名称

【十三、一段多镜头复制模板】
下面名称只是占位。出成品时改成本段真实图片名称。

无局部入画：
For the target video, at 0.00 seconds into the target video, @<身份图> is used only for the character's identity, face structure, hair, body and full outfit including shoes, not for standing pose or expression; @<场景图> is used only for the scene space, lighting and key props.

integrated_multimodal_description: [Shot 1] Live-action, cinematic. Character @<身份图> is in scene @<场景图>. [屏幕左右、胸口和脚尖朝向、一件动作，持续到切点]. [能看见脸则写眉眼嘴和视线；看不见脸则写 faces are not readable]. The character's lips remain completely closed. No speech, no talking, no human voice. No blank idol face toward camera. [Shot 2] At 00:04.000, the camera cuts to [承接镜头1的左右、朝向、接触、表情]. [本镜一件动作 + 可见结果]. [脸若可见：先写表情仍是上一镜结束状态，再写本镜五官变化]. The character's lips remain completely closed. No speech, no talking, no human voice. [Shot 3] At 00:08.000, the camera cuts to [仅当已用+本镜≤10秒才写进本段]. The young man with a clear young male Mandarin voice (S1) speaks Mandarin Chinese only, not English, and says: <d>[Chinese] 中文原句。</d> While speaking, his eyes stay on the listener and his mouth shapes only that line. After the last syllable the mouth closes and the expression remains. This shot holds until 00:0Y.000.
overall_soundscape: [整段脚步、衣料、撞击、环境声]. No extra voices besides the intended Mandarin line if any.
non_diegetic_music: N/A

有手或脚入画：
For the target video, at 0.00 seconds into the target video, @<身份图> is used only for the woman's identity, face structure, hair, body and outfit, not for pose, expression or the locked body-part detail; @<场景图> is used only for the scene space, lighting and key props; @<局部图> is used only for this same woman's right hand: shape, color and scale.

integrated_multimodal_description: [Shot 1] Live-action, cinematic. Character @<身份图> is in scene @<场景图>. [屏幕左右、朝向、一件动作]. The grey coat stays buttoned and the sleeve does not ride up. Her right hand matches @<局部图> exactly and belongs to the same body as @<身份图>: same skin tone, same shape and scale. [本镜对手或脚只做一件可见动作]. Do not redesign the locked hand. No extra fingers, no melted wrist, no black smudge, no color swap. [脸若可见则写表情；本镜是手部特写则写 faces are not readable]. The character's lips remain completely closed. No speech, no talking, no human voice. [Shot 2] At 00:04.000, the camera cuts to [承接衣袖仍放下、手仍匹配局部图、左右朝向不变]. [一件动作 + 可见结果]. At the end of the shot her right hand still matches @<局部图>. It does not change style. This shot holds until 00:0Y.000.
overall_soundscape: [衣料、脚步、呼吸、环境声]. No extra voices besides the intended Mandarin line if any.
non_diegetic_music: N/A
"""


def _nearest_grid(n: int) -> int:
    """最靠近的 17k+5。同样近时取较长。"""
    n = int(n)
    if n <= 5:
        return 5
    k_lo = int(math.floor((n - 5) / 17.0))
    lo = 17 * k_lo + 5
    hi = lo + 17
    if lo < 5:
        lo = 5
    if abs(n - hi) <= abs(n - lo):
        return int(hi)
    return int(lo)


def _as_bool(val, default=False):
    if isinstance(val, str):
        return val.strip().lower() in ("1", "true", "yes", "on", "是")
    if val is None:
        return default
    return bool(val)


def snap_frames(seconds: float, fps: float = _FPS) -> int:
    """建议秒数吸附到 17k+5，最长 15 秒。"""
    fps = max(1.0, float(fps or _FPS))
    n = int(round(float(seconds) * fps))
    cap = _nearest_grid(int(round(_MAX_SECONDS * fps)))
    snapped = _nearest_grid(max(5, n))
    if snapped > cap:
        snapped = cap
    if snapped < 5:
        snapped = 5
    return int(snapped)


def track_seconds(frames: int, fps: float = _FPS) -> float:
    fps = max(1.0, float(fps or _FPS))
    raw = float(frames) / fps
    return int(raw * 100 + 0.5) / 100.0


def clean_name(raw) -> str:
    s = str(raw or "").strip()
    if s.startswith("@"):
        s = s[1:].strip()
    if len(s) >= 2 and s[0] == "<" and s[-1] == ">" and s.count("<") == 1:
        s = s[1:-1].strip()
    return s


def _show_name(raw) -> str:
    name = clean_name(raw)
    if not name:
        return "无"
    return f"@<{name}>"


def _cap_seconds(cap) -> int:
    try:
        n = int(float(cap))
    except (TypeError, ValueError):
        n = int(_SEGMENT_CAP)
    if n < 1:
        n = 1
    if n > int(_SEGMENT_CAP):
        n = int(_SEGMENT_CAP)
    return int(n)


def _narrative_system() -> str:
    old = (
        "一次把故事全部切完。不要复述故事，不要写分析。\n"
        "{\"count\":段数,\"segments\":[{\"seconds\":6,\"prompt\":\"英文H3整段\",\"zh\":\"中文对照\",\"next\":\"下一段承接\"}]}"
    )
    new = (
        "本批最多 %d 段，不要一次写完全部故事。不要写分析。故事里的事件、对白、结果必须逐件落进某一段，不许跳过、不许用一句话带过。对白原句放进 <d>[Chinese] 原句。</d>。\n"
        "{\"count\":段数,\"covered\":[本批写到的事件序号],\"done\":false,\"segments\":[{\"seconds\":6,\"prompt\":\"【第N段】英文H3整段\",\"zh\":\"中文对照\",\"next\":\"下一段承接\"}]}"
    ) % _BATCH_N
    if old not in SYSTEM_PROMPT:
        return SYSTEM_PROMPT
    return SYSTEM_PROMPT.replace(old, new, 1)


def make_system_prompt(think=False, cap=_SEGMENT_CAP, mode="快节奏") -> str:
    if str(mode or "") == "叙事":
        return _narrative_system().replace("{CAP}", str(_cap_seconds(cap)))
    text = SYSTEM_PROMPT.replace("{CAP}", str(_cap_seconds(cap)))
    if _as_bool(think):
        return text.replace(
            "不要思考，不要写思考过程。只返回一个 JSON 对象",
            "可以先思考，思考结束后只返回一个 JSON 对象",
            1,
        )
    return text


def build_user(story: str, identity: str, scene: str, part: str, think=False, cap=_SEGMENT_CAP) -> str:
    cap_n = _cap_seconds(cap)
    text = str(story or "").strip()
    tag = "/think\n" if _as_bool(think) else "/no_think\n"
    return (
        tag
        + f"把下面故事全部切成 H3 段。能装进同一段的镜头写进同一条 prompt，每段最长 {cap_n} 秒。一次返回全部 segments，不要只写第一段。每条 prompt 的开头必须写【第N段】（N 从1开始，按故事顺序），如【第1段】。只返回 JSON。\n"
        "本段出现的人物、场景、动物和关键道具，用故事里的中文名写进 @<名称>。下面图名不是「无」就原样用。禁止写 @<身份图>、@<场景图>、@<局部图>。\n"
        f"身份图名：{_show_name(identity)}\n"
        f"场景图名：{_show_name(scene)}\n"
        f"局部图名：{_show_name(part)}\n"
        "故事：\n"
        f"{text}"
    )


_EVENT_SYSTEM = """你只列故事事件。不要思考，不要写思考过程。不要写分析，不要写镜头。只返回一个 JSON 对象，不要 Markdown，不要解释，不要代码块。
{"events":["按故事顺序的一件事"]}
每个动作、每句对白、每个结果单独一件。不许跳过，不许合并，不许用一句话带过。对白保持原句。"""


def _mode_name(mode) -> str:
    return "叙事" if str(mode or "").strip() == "叙事" else "快节奏"


def _is_api_model(name: str) -> bool:
    return str(name or "").strip().lower() == "api"


def build_events_user(story: str, identity: str, scene: str, part: str) -> str:
    text = str(story or "").strip()
    return (
        "/no_think\n"
        "先只列事件清单，不要写 segments，不要写镜头，不要写分析。\n"
        "按故事顺序，每个动作、每句对白、每个结果各写一件。不许合并，不许漏，不许用一句话带过。对白保持原句。\n"
        "只返回 JSON：{\"events\":[\"...\"]}\n"
        "故事：\n"
        f"{text}"
    )


def build_batch_user(story: str, identity: str, scene: str, part: str, cap, events, prev_next: str) -> str:
    cap_n = _cap_seconds(cap)
    lines = []
    for i, ev in enumerate(list(events or []), 1):
        lines.append("%d. %s" % (i, ev))
    follow = str(prev_next or "").strip() or "这是第一批，从故事开头写。"
    return (
        "/no_think\n"
        + "把还没写的事件写成 H3 段。本批最多 %d 段。能装进同一段的镜头写进同一条 prompt，每段最长 %d 秒。每条 prompt 开头必须写【第N段】（N 是本段在整条片子里从1开始的序号，按故事顺序；续批时接着上批段号往后数）。\n" % (_BATCH_N, cap_n)
        + "不许跳过清单里的事件，不许用一句话带过。对白原句放进 <d>[Chinese] 原句。</d>。全程无字幕。\n"
        + "从上一批结尾接着写，不要从头再写。\n"
        + "上一段承接：%s\n" % follow
        + "只返回 JSON。count 等于本批段数。covered 填本批写进段里的事件序号。全部写完时 done 为 true，段数可以少于 %d。\n" % _BATCH_N
        + "本段出现的人物、场景、动物和关键道具，用故事里的中文名写进 @<名称>。下面图名不是「无」就原样用。禁止写 @<身份图>、@<场景图>、@<局部图>。\n"
        + "身份图名：%s\n" % _show_name(identity)
        + "场景图名：%s\n" % _show_name(scene)
        + "局部图名：%s\n" % _show_name(part)
        + "待写事件：\n"
        + "\n".join(lines)
        + "\n故事：\n"
        + str(story or "").strip()
    )


def _clock_seconds(minute: str, second: str) -> float:
    return int(minute) * 60 + float(second)


def _range_overlap(text: str) -> bool:
    spans = []
    for a, b in _RANGE_RE.findall(text or ""):
        start, end = float(a), float(b)
        if end > start:
            spans.append((start, end))
    spans.sort()
    for i in range(1, len(spans)):
        if spans[i][0] <= spans[i - 1][1]:
            return True
    return False


def _shot_overlap(prompt: str) -> bool:
    times = [_clock_seconds(m.group(1), m.group(2)) for m in _AT_RE.finditer(prompt or "")]
    for i in range(1, len(times)):
        if times[i] <= times[i - 1]:
            return True
    return False


def _last_until(prompt: str):
    found = list(_UNTIL_RE.finditer(prompt or ""))
    if not found:
        return None
    m = found[-1]
    return _clock_seconds(m.group(1), m.group(2))


def _until_stamp(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    whole = int(math.floor(seconds + 1e-6))
    ms = int(round((seconds - whole) * 1000))
    if ms >= 1000:
        whole += 1
        ms -= 1000
    if whole > 99:
        whole = 99
    return f"00:{whole:02d}.{ms:03d}"


def _tidy_seconds(value, cap):
    cap_n = float(_cap_seconds(cap))
    seconds = _as_seconds(value)
    if seconds is None or seconds <= 0:
        return None
    if seconds > cap_n:
        seconds = cap_n
    if abs(seconds - round(seconds)) < 1e-6:
        return int(round(seconds))
    return round(seconds, 2)


def _ensure_character(prompt: str, ident: str, scene_name: str) -> str:
    if not ident or re.search(r"Character\s+@", prompt or ""):
        return prompt
    scene_bit = f" is in scene @<{scene_name}>" if scene_name else ""
    sentence = f"Character @<{ident}>{scene_bit}."
    found = re.search(r"\[Shot\s+1\]", prompt or "", re.I)
    if found:
        return prompt[:found.end()] + " " + sentence + prompt[found.end():]
    return sentence + " " + prompt


def _ensure_until(prompt: str, seconds) -> str:
    stamp = _until_stamp(seconds)
    sentence = f"This shot holds until {stamp}"
    holds = list(_HOLD_RE.finditer(prompt or ""))
    if not holds:
        text = str(prompt or "").rstrip()
        if text and not text.endswith("."):
            text += "."
        return (text + " " + sentence + ".").strip()
    last = holds[-1]
    return prompt[:last.start()] + sentence + prompt[last.end():]


def prepare_rows(rows, identity="", scene="", part="", cap=_SEGMENT_CAP) -> list:
    """补上轨道能用的绑定句和结束秒。同一段里的多个镜头留在一条 prompt。"""
    ident = clean_name(identity)
    scene_name = clean_name(scene)
    _ = part
    out = []
    for row in list(rows or []):
        if not isinstance(row, dict):
            continue
        prompt = str(row.get("prompt") or row.get("英文") or "").strip()
        seconds = _tidy_seconds(row.get("seconds", row.get("秒")), cap)
        if seconds is None:
            until = _last_until(prompt)
            seconds = _tidy_seconds(until, cap) if until else None
        if seconds is None:
            seconds = min(4, _cap_seconds(cap))
        if prompt:
            prompt = _ensure_character(prompt, ident, scene_name)
            prompt = _ensure_until(prompt, seconds)
        item = dict(row)
        item["seconds"] = seconds
        item["prompt"] = prompt
        out.append(item)
    return out


def _has_at(prompt: str, name: str) -> bool:
    if not name:
        return True
    return f"@<{name}>" in prompt or f"@{name}" in prompt


def _dialogue_translated(prompt: str) -> bool:
    for inner in _D_RE.findall(prompt or ""):
        if "[Chinese]" not in inner or not _CN_RE.search(inner):
            return True
    if _SAYS_EN_RE.search(prompt or "") and "[Chinese]" not in (prompt or ""):
        return True
    return False


def _strip_think(text: str) -> str:
    raw = _THINK_RE.sub("", str(text or ""))
    raw = re.sub(r"<think>[\s\S]*$", "", raw, flags=re.I)
    raw = re.sub(r"<thinking>[\s\S]*$", "", raw, flags=re.I)
    return raw


def extract_json(text: str):
    raw = _strip_think(text)
    raw = _FENCE_RE.sub("", raw).strip()
    try:
        return json.loads(raw)
    except Exception:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start = raw.find(opener)
        end = raw.rfind(closer)
        if start < 0 or end <= start:
            continue
        try:
            return json.loads(raw[start:end + 1])
        except Exception:
            continue
    recovered = _recover_loose(raw)
    if recovered:
        return recovered
    raise ValueError("没有返回分段")


def _as_seconds(value):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _recover_segments(raw: str):
    marker = re.search(r'"segments"\s*:\s*\[', raw or "", re.I)
    if not marker:
        return None
    body = raw[marker.end():]
    decoder = json.JSONDecoder()
    rows = []
    i = 0
    n = len(body)
    while i < n:
        while i < n and body[i] in " \n\r\t,":
            i += 1
        if i >= n or body[i] == "]":
            break
        try:
            obj, used = decoder.raw_decode(body, i)
        except Exception:
            break
        if isinstance(obj, dict):
            rows.append(obj)
        i += used
    if not rows:
        return None
    return {"segments": rows}


def _recover_loose(raw: str):
    found = _recover_segments(raw)
    if found and found.get("segments"):
        return found
    decoder = json.JSONDecoder()
    rows = []
    i = 0
    n = len(raw or "")
    while i < n:
        j = raw.find("{", i)
        if j < 0:
            break
        try:
            obj, used = decoder.raw_decode(raw, j)
        except Exception:
            i = j + 1
            continue
        if isinstance(obj, dict):
            nested = obj.get("segments")
            if isinstance(nested, list) and nested:
                return obj
            if obj.get("prompt") or obj.get("英文"):
                rows.append(obj)
        i = j + max(int(used), 1)
    if rows:
        return {"segments": rows}
    return None


def _progress_counts(text: str):
    raw = _strip_think(text)
    total = 0
    found = _COUNT_RE.search(raw or "")
    if found:
        total = int(found.group(1))
    done = 0
    try:
        rec = _recover_loose(raw)
        if isinstance(rec, dict) and isinstance(rec.get("segments"), list):
            done = len(rec["segments"])
    except Exception:
        done = 0
    if total and done > total:
        total = done
    return done, total


def _rows_from_payload(payload) -> list:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        rows = payload.get("segments")
        if rows is None:
            rows = payload.get("段落")
        if isinstance(rows, list):
            return rows
    raise ValueError("JSON 里没有 segments")


def annotate_segments(rows, identity="", scene="", part="", fps=_FPS, cap=_SEGMENT_CAP) -> list:
    ident = clean_name(identity)
    scene_name = clean_name(scene)
    part_name = clean_name(part)
    fps = max(1.0, float(fps or _FPS))
    cap_n = float(_cap_seconds(cap))
    out = []
    for row in list(rows or [])[:40]:
        if not isinstance(row, dict):
            continue
        seconds = _as_seconds(row.get("seconds", row.get("秒")))
        slot, prompt = _strip_slot(row.get("prompt") or row.get("英文") or "")
        if not slot:
            try:
                slot = int(row.get("slot") or 0)
            except (TypeError, ValueError):
                slot = 0
        zh = str(row.get("zh") or row.get("中文") or "").strip()
        nxt = str(row.get("next") or row.get("承接") or "").strip()
        issues = []
        if ident and not re.search(r"Character\s+@", prompt):
            issues.append("缺 Character @")
        if ident and not _has_at(prompt, ident):
            issues.append("未写身份图")
        if scene_name and not _has_at(prompt, scene_name):
            issues.append("未写场景图")
        if part_name and not _has_at(prompt, part_name):
            issues.append("未写局部图")
        if _dialogue_translated(prompt):
            issues.append("台词被翻成英文")
        if _range_overlap(zh) or _range_overlap(prompt) or _shot_overlap(prompt):
            issues.append("秒数首尾重叠")
        frames = 0
        shown = 0.0
        if seconds is None or seconds <= 0:
            issues.append("秒数无效")
        else:
            if seconds > cap_n + 1e-6:
                issues.append("超过 %d 秒" % int(cap_n))
            until = _last_until(prompt)
            if until is None or abs(until - seconds) > 0.05:
                issues.append("秒数与最后一镜不一致")
            frames = snap_frames(min(seconds, _MAX_SECONDS), fps)
            shown = track_seconds(frames, fps)
        # 去重并保持顺序
        uniq = []
        for item in issues:
            if item not in uniq:
                uniq.append(item)
        out.append({
            "seconds": seconds if seconds is not None else "",
            "prompt": prompt,
            "zh": zh,
            "next": nxt,
            "frames": frames,
            "track_seconds": shown,
            "issues": uniq,
            "slot": slot,
        })
    if not out:
        raise ValueError("没有分段")
    return out


# ---- 定点填入标记【第N段】 ----
_SLOT_RE = re.compile(r"^\s*【\s*第\s*(\d+)\s*段\s*】\s*")
_SLOT_ANY_RE = re.compile(r"【\s*第\s*(\d+)\s*段\s*】")

def _strip_slot(prompt: str):
    """返回 (段号或0, 剥掉【第N段】标记后的prompt)。支持任意位置的标记，通常写在段首。"""
    text = str(prompt or "").strip()
    m = _SLOT_RE.match(text)
    if m:
        return int(m.group(1)), _SLOT_RE.sub("", text, count=1).strip()
    m = _SLOT_ANY_RE.search(text)
    if m:
        return int(m.group(1)), _SLOT_ANY_RE.sub("", text, count=1).strip()
    return 0, text


_DIRECTOR_HEAD_RE = re.compile(r"(?m)^[ \t]*(?:第\s*\d+\s*段\s*[：:]|【\s*第\s*\d+\s*段\s*】)")
_DIRECTOR_FOR_RE = re.compile(r"For the target video", re.I)
_DIRECTOR_MUSIC_RE = re.compile(r"non_diegetic_music\s*:\s*N/A", re.I)
_DIRECTOR_SUGGEST_RE = re.compile(r"建议生成\s*(\d+(?:\.\d+)?)\s*秒")
_DIRECTOR_PLEASE_RE = re.compile(r"请生成\s*(\d+(?:\.\d+)?)\s*秒")
_DIRECTOR_FENCE_RE = re.compile(r"```(?:[A-Za-z0-9_+-]*)?")


def _director_plain(text: str) -> str:
    raw = _strip_think(text or "")
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    return _DIRECTOR_FENCE_RE.sub("", raw)


def _director_prompt(block: str) -> str:
    found = _DIRECTOR_FOR_RE.search(block)
    if not found:
        return ""
    tail = block[found.start():]
    music = _DIRECTOR_MUSIC_RE.search(tail)
    if music:
        prompt = tail[:music.end()]
    else:
        stop = re.search(r"中文对照|这是第", tail)
        prompt = tail[:stop.start()] if stop else tail
    return prompt.strip()


def _director_number(match):
    value = float(match.group(1))
    if abs(value - round(value)) < 1e-6:
        return int(round(value))
    return round(value, 2)


def _director_seconds(block: str, prompt: str):
    found = _DIRECTOR_FOR_RE.search(block)
    head = block[:found.start()] if found else block
    match = _DIRECTOR_SUGGEST_RE.search(head)
    if not match:
        match = _DIRECTOR_PLEASE_RE.search(block)
    if match:
        return _director_number(match)
    return _last_until(prompt)


def _director_zh(block: str) -> str:
    match = re.search(r"中文对照\s*[：:]\s*(.*?)(?=这是第|$)", block, re.S)
    if not match:
        return ""
    return match.group(1).strip()


def _director_next(block: str) -> str:
    marks = list(re.finditer(r"这是第", block))
    if marks:
        tail = block[marks[-1].start():]
    else:
        zh = re.search(r"中文对照", block)
        tail = block[zh.end():] if zh else block
    if "全片结束" in tail:
        return "全片结束"
    match = re.search(r"应从(.*?)接着", tail, re.S)
    if not match:
        return ""
    return match.group(1).strip()


def _rows_from_director_body(text: str) -> list:
    raw = _director_plain(text)
    heads = list(_DIRECTOR_HEAD_RE.finditer(raw))
    blocks = []
    if heads:
        for i, hit in enumerate(heads):
            end = heads[i + 1].start() if i + 1 < len(heads) else len(raw)
            blocks.append(raw[hit.start():end])
    else:
        hits = list(_DIRECTOR_FOR_RE.finditer(raw))
        for i, hit in enumerate(hits):
            end = hits[i + 1].start() if i + 1 < len(hits) else len(raw)
            blocks.append(raw[hit.start():end])
    rows = []
    for block in blocks:
        slot, _ = _strip_slot(block)              # 段头【第N段】在 block 最前面
        prompt = _director_prompt(block)
        if not prompt:
            continue
        slot2, prompt = _strip_slot(prompt)       # 双保险：正文里若也带标记
        if slot2:
            slot = slot2
        row = {
            "prompt": prompt,
            "zh": _director_zh(block),
            "next": _director_next(block),
        }
        if slot:
            row["slot"] = slot
        seconds = _director_seconds(block, prompt)
        if seconds is not None:
            row["seconds"] = seconds
        rows.append(row)
    if not rows:
        raise ValueError("没有返回分段")
    return rows


def parse_model_text(text: str, identity="", scene="", part="", fps=_FPS, cap=_SEGMENT_CAP) -> list:
    rows = None
    try:
        payload = extract_json(text)
        rows = _rows_from_payload(payload)
    except Exception:
        rows = None
    if not rows:
        rows = _rows_from_director_body(text)
    return annotate_segments(prepare_rows(rows, identity, scene, part, cap), identity, scene, part, fps, cap)


def _is_anchor(seg: dict) -> bool:
    kind = str((seg or {}).get("type") or "")
    return kind not in ("text", "ghost")


def plan_layout(existing, items, fps=_FPS) -> dict:
    fps = max(1.0, float(fps or _FPS))
    cursor = 0
    has_media = False
    for seg in existing or []:
        if not isinstance(seg, dict) or not _is_anchor(seg):
            continue
        has_media = True
        end = float(seg.get("start") or 0) + float(seg.get("length") or 0)
        cursor = max(cursor, int(math.ceil(end - 1e-6)))
    if not has_media:
        cursor = 0
    placed = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        prompt = str(item.get("prompt") or "").strip()
        if not prompt:
            continue
        seconds = _as_seconds(item.get("seconds"))
        if seconds is None or seconds <= 0:
            seconds = 5.0
        given = item.get("frames")
        try:
            frames = int(given)
        except (TypeError, ValueError):
            frames = 0
        if frames <= 0:
            frames = snap_frames(min(float(seconds), _MAX_SECONDS), fps)
        placed.append({
            "start": int(cursor),
            "length": int(frames),
            "prompt": prompt,
            "seconds": seconds,
            "track_seconds": track_seconds(frames, fps),
        })
        cursor += int(frames)
    if not placed:
        raise ValueError("没有可填的提示词")
    return {"segments": placed, "total_frames": int(cursor)}


_CLIP_REST = {
    "_补帧.mp4": 0,
    "_脸修.mp4": 1,
    "_超分.mp4": 2,
    "_超分补帧.mp4": 3,
    ".mp4": 4,
}


def _safe_folder_name(name: str) -> str:
    s = str(name or "").strip()
    s = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", s)
    return s.strip(" .")[:120]


def _clip_index_and_rank(filename: str):
    name = os.path.basename(str(filename or ""))
    m = re.match(r"^(\d+)(_补帧|_脸修|_超分补帧|_超分)?\.mp4$", name, re.I)
    if not m:
        return None
    rest = (m.group(2) or "").lower() + ".mp4"
    rank = _CLIP_REST.get(rest)
    if rank is None:
        return None
    return int(m.group(1)), int(rank)


def scan_clip_dir(root: str, subfolder: str = "") -> list:
    if not root or not os.path.isdir(root):
        return []
    found = {}
    try:
        names = os.listdir(root)
    except OSError:
        return []
    for name in names:
        parsed = _clip_index_and_rank(name)
        if not parsed:
            continue
        idx, rank = parsed
        path = os.path.join(root, name)
        try:
            stat = os.stat(path)
            if not os.path.isfile(path) or stat.st_size <= 64:
                continue
        except OSError:
            continue
        prev = found.get(idx)
        if prev is None or rank < prev["rank"]:
            found[idx] = {
                "index": idx,
                "filename": name,
                "subfolder": subfolder,
                "type": "output",
                "rank": rank,
                "mtime": int(stat.st_mtime),
                "size": int(stat.st_size),
            }
    rows = []
    for idx in sorted(found):
        item = dict(found[idx])
        item.pop("rank", None)
        rows.append(item)
    return rows


def clip_preview_name(filename: str) -> str:
    raw = str(filename or "").replace("\\", "/").strip()
    if not raw or "/" in raw or raw != os.path.basename(raw):
        raise FileNotFoundError("找不到视频")
    if _clip_index_and_rank(raw) is None:
        raise FileNotFoundError("找不到视频")
    return raw


def clip_file_path(folder: str, filename: str) -> str:
    base = clip_preview_name(filename)
    _name, root = _output_folder(folder)
    path = os.path.abspath(os.path.join(root, base))
    if os.path.normcase(os.path.dirname(path)) != os.path.normcase(os.path.abspath(root)):
        raise FileNotFoundError("找不到视频")
    if not os.path.isfile(path):
        raise FileNotFoundError("找不到视频")
    return path


def list_clip_files(folder: str) -> dict:
    import folder_paths

    name = _safe_folder_name(folder)
    if not name:
        raise ValueError("先同步文件夹")
    root = os.path.join(folder_paths.get_output_directory(), name)
    return {"folder": name, "clips": scan_clip_dir(root, name)}


def _output_folder(folder: str) -> tuple:
    import folder_paths

    name = _safe_folder_name(folder)
    if not name:
        raise ValueError("先同步文件夹")
    base = os.path.abspath(folder_paths.get_output_directory())
    root = os.path.abspath(os.path.join(base, name))
    try:
        common = os.path.commonpath([base, root])
    except ValueError as e:
        raise ValueError("找不到文件夹") from e
    if os.path.normcase(common) != os.path.normcase(base) or not os.path.isdir(root):
        raise ValueError("找不到文件夹")
    return name, root


def clear_clip_files(folder: str) -> dict:
    name, root = _output_folder(folder)
    removed = 0
    for fn in os.listdir(root):
        path = os.path.join(root, fn)
        if not os.path.isfile(path):
            continue
        if os.path.splitext(fn)[1].lower() not in _VIDEO_EXT:
            continue
        try:
            os.remove(path)
            removed += 1
        except OSError as e:
            log.warning("[LazyH3] 清除视频失败 %s: %s", fn, e)
    return {"folder": name, "removed": removed, "clips": scan_clip_dir(root, name)}


def _json_body(request):
    return request.json()


def _llm_root() -> str:
    import folder_paths

    root = os.path.join(folder_paths.models_dir, "LLM")
    os.makedirs(root, exist_ok=True)
    try:
        known = folder_paths.folder_names_and_paths.get("LLM")
        paths = list(known[0]) if known else []
        abs_paths = {os.path.abspath(p) for p in paths}
        if os.path.abspath(root) not in abs_paths:
            folder_paths.add_model_folder_path("LLM", root)
    except Exception:
        pass
    return root


def scan_llm_files(root: str) -> list:
    """models/LLM 里的文本模型。跳过 mmproj 和未下完的临时文件。"""
    found = []
    if not root or not os.path.isdir(root):
        return found
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [name for name in dirnames if not name.startswith(".")]
        for name in filenames:
            low = name.lower()
            if not low.endswith(_LLM_EXTS):
                continue
            if "mmproj" in low or ".part" in low or low.endswith(".tmp"):
                continue
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root).replace("\\", "/")
            if rel.startswith("../") or rel == "..":
                continue
            found.append(rel)
    found.sort(key=lambda item: item.lower())
    return found


def list_llm_models() -> list:
    try:
        root = _llm_root()
    except Exception:
        return ["无", "API"]
    try:
        import folder_paths

        folder_paths.filename_list_cache.pop("LLM", None)
    except Exception:
        pass
    return ["无", "API"] + scan_llm_files(root)


def _model_path(name: str) -> str:
    picked = str(name or "").strip().replace("\\", "/")
    if not picked or picked == "无":
        raise ValueError("先选择模型")
    root = os.path.abspath(_llm_root())
    path = os.path.abspath(os.path.join(root, picked.replace("/", os.sep)))
    root_key = os.path.normcase(root)
    path_key = os.path.normcase(path)
    if os.path.commonpath([root_key, path_key]) != root_key or not os.path.isfile(path):
        raise ValueError("找不到模型文件")
    return path


def _message_text(message) -> str:
    if not isinstance(message, dict):
        return ""
    content = str(message.get("content") or "").strip()
    reason = str(message.get("reasoning_content") or "").strip()
    if content and ("{" in content or "[" in content or not reason):
        return content
    return reason or content


def _gguf_info(path: str) -> dict:
    info = {"arch": "", "nextn": 0, "blocks": 0}
    try:
        from gguf import GGUFReader

        reader = GGUFReader(path)
        for field in reader.fields.values():
            name = str(field.name or "")
            if name == "general.architecture":
                info["arch"] = str(field.contents() or "")
            elif name.endswith(".nextn_predict_layers"):
                info["nextn"] = int(field.contents() or 0)
            elif name.endswith(".block_count"):
                info["blocks"] = int(field.contents() or 0)
    except Exception as e:
        log.warning("[LazyH3] 读模型信息失败: %s", e)
    return info


def _load_fail_text(log_text: str, err) -> str:
    blob = str(log_text or "") + "\n" + str(err or "")
    if "ssm_conv1d" in blob or "wrong number of tensors" in blob:
        return "这个 Qwen3.8 模型带 MTP 层，当前 llama.cpp 加载不了"
    found = re.search(r"missing tensor '([^']+)'", blob)
    if found:
        return "模型缺张量：" + found.group(1)
    low = blob.lower()
    if "memory" in low or "cuda" in low or "alloc" in low:
        return "显存不够，换小一点的模型"
    brief = re.sub(r"\s+", " ", str(err or "")).strip()[:120]
    if "Failed to load model from file" in str(err or ""):
        return "模型加载失败"
    return "生成失败：" + (brief or "未知错误")


class _CLog:
    def __enter__(self):
        self.text = ""
        self._tmp = None
        self._out = None
        self._err = None
        try:
            import tempfile as _tf

            self._tmp = _tf.TemporaryFile()
            self._out = os.dup(1)
            self._err = os.dup(2)
            os.dup2(self._tmp.fileno(), 1)
            os.dup2(self._tmp.fileno(), 2)
        except Exception:
            pass
        return self

    def __exit__(self, *_exc):
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        if self._out is not None:
            try:
                os.dup2(self._out, 1)
                os.close(self._out)
            except Exception:
                pass
        if self._err is not None:
            try:
                os.dup2(self._err, 2)
                os.close(self._err)
            except Exception:
                pass
        if self._tmp is not None:
            try:
                self._tmp.seek(0)
                self.text = self._tmp.read().decode("utf-8", "replace")
            except Exception:
                self.text = ""
            try:
                self._tmp.close()
            except Exception:
                pass
        return False


def _gpu_layers(path: str, blocks: int) -> int:
    try:
        import torch

        if not torch.cuda.is_available():
            return 0
        free, _total = torch.cuda.mem_get_info()
        free_gb = float(free) / (1024 ** 3)
    except Exception:
        return -1
    size_gb = os.path.getsize(path) / (1024 ** 3)
    layers = max(8, int(blocks or 32))
    budget = max(0.5, free_gb - 2.5)
    if size_gb <= 0:
        return -1
    n = int(layers * (budget / (size_gb * 1.2)))
    return max(0, min(layers, n))


def _no_think_handler(llm):
    try:
        from llama_cpp.llama_chat_format import (
            Jinja2ChatFormatter,
            chat_formatter_to_chat_completion_handler,
        )
    except Exception:
        return None
    template = ""
    try:
        template = str((llm.metadata or {}).get("tokenizer.chat_template") or "")
    except Exception:
        template = ""
    if not template.strip():
        return None
    formatter = Jinja2ChatFormatter(
        template=template,
        eos_token="<|im_end|>",
        bos_token="<|endoftext|>",
        add_generation_prompt=True,
    )

    class _Wrap:
        def __init__(self, inner):
            self.inner = inner

        def __call__(self, *, messages, **kwargs):
            kwargs["enable_thinking"] = False
            return self.inner(messages=messages, **kwargs)

    try:
        return chat_formatter_to_chat_completion_handler(_Wrap(formatter))
    except Exception:
        return None


def _fit_budget(path: str, system: str, user: str, think: bool):
    """单次输出上限。叙事每一批仍用这一次的上限，不把整条故事塞进同一次。"""
    size_gb = 0.0
    if path and os.path.isfile(path):
        size_gb = os.path.getsize(path) / (1024 ** 3)
    approx = int((len(system) + len(user)) / 1.5) + 128
    base = 8192 if size_gb >= 10 else 16384
    free_gb = 0.0
    try:
        import torch

        if torch.cuda.is_available():
            free, _total = torch.cuda.mem_get_info()
            free_gb = float(free) / (1024 ** 3)
    except Exception:
        free_gb = 0.0
    if size_gb >= 10:
        ceiling = 24576 if free_gb >= 8 else 16384
    else:
        ceiling = 24576
    need = approx + 4096
    n_ctx = base
    if need > n_ctx:
        stepped = int(((need + 2047) // 2048) * 2048)
        n_ctx = min(ceiling, max(base, stepped))
    max_tokens = max(1024, min(8192, n_ctx - approx - 64))
    budget = 0
    if think:
        budget = min(1024, max(128, max_tokens // 5))
    return int(n_ctx), int(max_tokens), int(budget)


def _event_list(payload) -> list:
    raw = None
    if isinstance(payload, dict):
        raw = payload.get("events")
        if raw is None:
            raw = payload.get("事件")
    elif isinstance(payload, list):
        raw = payload
    out = []
    for item in list(raw or []):
        if isinstance(item, str):
            text = item.strip()
        elif isinstance(item, dict):
            text = str(item.get("text") or item.get("事件") or item.get("event") or "").strip()
        else:
            text = str(item or "").strip()
        if text:
            out.append(text)
    return out


def _covered_indexes(raw, n: int) -> list:
    out = []
    if not isinstance(raw, list):
        return out
    for item in raw:
        try:
            k = int(item)
        except (TypeError, ValueError):
            continue
        if 1 <= k <= n and k not in out:
            out.append(k)
    return out


def _drop_covered(events, covered) -> tuple:
    if not covered:
        return list(events or []), False
    drop = set(covered)
    kept = [ev for i, ev in enumerate(list(events or []), 1) if i not in drop]
    return kept, True


def _pack_segments(rows) -> str:
    clean = []
    for row in list(rows or []):
        if not isinstance(row, dict):
            continue
        clean.append({
            "seconds": row.get("seconds", row.get("秒")),
            "prompt": row.get("prompt") or row.get("英文") or "",
            "zh": row.get("zh") or row.get("中文") or "",
            "next": row.get("next") or row.get("承接") or "",
        })
    return json.dumps({"count": len(clean), "segments": clean}, ensure_ascii=False)


def _read_batch(text: str):
    payload = extract_json(text)
    if isinstance(payload, list):
        return payload, [], False
    if not isinstance(payload, dict):
        return [], [], False
    rows = payload.get("segments")
    if rows is None:
        rows = payload.get("段落")
    if not isinstance(rows, list):
        rows = []
    return rows, payload.get("covered"), _as_bool(payload.get("done"))


def _ping(on_progress, done, total) -> None:
    if not on_progress:
        return
    try:
        on_progress(int(done or 0), int(total or 0))
    except Exception:
        pass


def _narrate_rounds(complete, story, identity, scene, part, cap, should_stop, on_progress):
    """先要事件清单，再每批最多 4 段。下一批带上一段的承接。"""
    if _stopped(should_stop):
        raise _Stopped()
    raw_events = str(complete(False, _EVENT_SYSTEM, build_events_user(story, identity, scene, part), None) or "").strip()
    if not raw_events:
        raise ValueError("没有返回事件清单")
    try:
        events = _event_list(extract_json(raw_events))
    except ValueError as e:
        raise ValueError("没有返回事件清单") from e
    if not events:
        raise ValueError("没有返回事件清单")
    _ping(on_progress, 0, len(events))
    sys_batch = make_system_prompt(False, cap, "叙事")
    rows = []
    prev_next = ""
    stall = 0
    remaining = list(events)
    for _ in range(_BATCH_MAX):
        if _stopped(should_stop):
            raise _Stopped()
        if not remaining or len(rows) >= 40:
            break
        base = len(rows)

        def hook(done, total, base=base):
            _ping(on_progress, base + int(done or 0), max(len(events), base + int(total or 0)))

        text = str(complete(
            False,
            sys_batch,
            build_batch_user(story, identity, scene, part, cap, remaining, prev_next),
            hook,
        ) or "").strip()
        if not text:
            raise ValueError("没有返回分段")
        try:
            batch, covered_raw, _done = _read_batch(text)
        except ValueError as e:
            raise ValueError("没有返回分段") from e
        if not batch:
            break
        rows.extend(batch)
        last = batch[-1] if isinstance(batch[-1], dict) else {}
        nxt = str(last.get("next") or last.get("承接") or "").strip()
        covered = _covered_indexes(covered_raw, len(remaining))
        remaining, moved = _drop_covered(remaining, covered)
        _ping(on_progress, len(rows), max(len(events), len(rows)))
        if not remaining:
            break
        if nxt:
            prev_next = nxt
        elif not prev_next:
            prev_next = "接着上一批最后的画面写，不要从头再写。"
        if not moved:
            stall += 1
            if stall >= 2:
                break
        else:
            stall = 0
    if not rows:
        raise ValueError("没有返回分段")
    warn = ""
    if remaining:
        warn = "还有 %d 件没写进段里" % len(remaining)
    return _pack_segments(rows), warn


_API_PRESETS = {
    "通义千问": "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
    "深度求索": "https://api.deepseek.com/v1/chat/completions",
    "智谱": "https://open.bigmodel.cn/api/paas/v4/chat/completions",
    "月之暗面": "https://api.moonshot.cn/v1/chat/completions",
    "豆包": "https://ark.cn-beijing.volces.com/api/v3/chat/completions",
    "腾讯混元": "https://api.hunyuan.cloud.tencent.com/v1/chat/completions",
    "硅基流动": "https://api.siliconflow.cn/v1/chat/completions",
    "阶跃星辰": "https://api.stepfun.com/v1/chat/completions",
    "百川": "https://api.baichuan-ai.com/v1/chat/completions",
    "零一万物": "https://api.lingyiwanwu.com/v1/chat/completions",
    "讯飞星火": "https://spark-api-open.xf-yun.com/v1/chat/completions",
    "MiniMax": "https://api.minimaxi.com/v1/chat/completions",
    "GPT": "https://api.openai.com/v1/chat/completions",
    "Grok": "https://api.x.ai/v1/chat/completions",
    "Gemini": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
    "Groq": "https://api.groq.com/openai/v1/chat/completions",
    "Mistral": "https://api.mistral.ai/v1/chat/completions",
    "OpenRouter": "https://openrouter.ai/api/v1/chat/completions",
    "Together": "https://api.together.xyz/v1/chat/completions",
    "Perplexity": "https://api.perplexity.ai/chat/completions",
    "Fireworks": "https://api.fireworks.ai/inference/v1/chat/completions",
    "Cerebras": "https://api.cerebras.ai/v1/chat/completions",
    "Cohere": "https://api.cohere.ai/compatibility/v1/chat/completions",
    "英伟达": "https://integrate.api.nvidia.com/v1/chat/completions",
    "lazy": "https://www.lazyexe.com/v1",
}


def _api_url(raw: str) -> str:
    url = str(raw or "").strip()
    if not url:
        raise ValueError("先填写接口")
    preset = _API_PRESETS.get(url)
    if preset:
        url = preset
    if not url.startswith("http://") and not url.startswith("https://"):
        url = "https://" + url
    url = url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return url + "/chat/completions"
    return url + "/v1/chat/completions"


def _api_piece_text(item) -> str:
    if isinstance(item, str):
        return item
    if not isinstance(item, dict):
        return ""
    kind = str(item.get("type") or "").strip().lower()
    if kind in ("reasoning", "thinking", "reasoning_content"):
        return ""
    piece = item.get("text")
    if not isinstance(piece, str):
        piece = item.get("content")
    if isinstance(piece, str):
        return piece
    return ""


def _api_message_text(message) -> str:
    """接口只取正文。多段列表拼文字，不收思考内容。"""
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, list):
        return "".join(_api_piece_text(item) for item in content).strip()
    if isinstance(content, dict):
        return _api_piece_text(content).strip()
    if content is None:
        return ""
    return str(content).strip()


def _api_decode(raw) -> str:
    if isinstance(raw, bytes):
        return raw.decode("utf-8", "replace")
    return str(raw or "")


def _api_is_sse_start(head: str, ctype: str) -> bool:
    kind = str(ctype or "").lower()
    if "event-stream" in kind:
        return True
    text = str(head or "").lstrip("\ufeff").lstrip()
    return text.startswith("data:") or text.startswith("event:")


def _api_gemini_text(payload) -> str:
    if not isinstance(payload, dict):
        return ""
    parts = []
    for cand in payload.get("candidates") or []:
        if not isinstance(cand, dict):
            continue
        content = cand.get("content")
        if isinstance(content, dict):
            for item in content.get("parts") or []:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item, str):
                    parts.append(item)
        elif isinstance(content, str):
            parts.append(content)
    return "".join(parts).strip()


def _api_reason_text(obj) -> str:
    if not isinstance(obj, dict):
        return ""
    for key in ("reasoning_content", "reasoning"):
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _api_sse_parts(obj):
    if not isinstance(obj, dict):
        return "", ""
    choice = (obj.get("choices") or [None])[0]
    content = ""
    reason = ""
    if isinstance(choice, dict):
        delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
        msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        content = _api_message_text(delta) or _api_message_text(msg) or str(choice.get("text") or "").strip()
        reason = _api_reason_text(delta) or _api_reason_text(msg)
    if not content and obj.get("type") == "content_block_delta":
        delta = obj.get("delta") if isinstance(obj.get("delta"), dict) else {}
        piece = delta.get("text")
        if isinstance(piece, str) and piece:
            content = piece
    if not content:
        content = _api_gemini_text(obj)
    return content, reason


def _api_sse_piece_text(obj) -> str:
    content, reason = _api_sse_parts(obj)
    return content or reason


def _api_collect_sse(lines, should_stop):
    chunks = []
    reasons = []
    last = {}
    for line in lines:
        if _stopped(should_stop):
            raise _Stopped()
        row = str(line or "").strip()
        if not row.startswith("data:"):
            continue
        piece = row[5:].strip()
        if not piece:
            continue
        if piece == "[DONE]":
            break
        try:
            obj = json.loads(piece)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        last = obj
        content, reason = _api_sse_parts(obj)
        if content:
            chunks.append(content)
        elif reason:
            reasons.append(reason)
        if obj.get("type") in ("message_stop", "content_block_stop"):
            break
    if chunks or reasons:
        msg = {"content": "".join(chunks)}
        if reasons:
            msg["reasoning_content"] = "".join(reasons)
        return {"choices": [{"message": msg}]}
    return last


def _api_unwrap(payload):
    cur = payload if isinstance(payload, dict) else {}
    for _ in range(3):
        if not isinstance(cur, dict):
            return {}
        if cur.get("choices") or cur.get("candidates"):
            return cur
        nxt = None
        for key in ("data", "result", "response"):
            inner = cur.get(key)
            if isinstance(inner, dict):
                nxt = inner
                break
            if isinstance(inner, str) and inner.strip():
                return {"choices": [{"message": {"content": inner.strip()}}]}
        if nxt is None:
            return cur
        cur = nxt
    return cur if isinstance(cur, dict) else {}


def _api_extract_text(payload) -> str:
    payload = _api_unwrap(payload)
    if not payload:
        return ""
    choice = (payload.get("choices") or [{}])[0]
    if isinstance(choice, dict):
        text = _api_message_text(choice.get("message") or {})
        if text:
            return text
        text = str(choice.get("text") or "").strip()
        if text:
            return text
        delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
        text = _api_message_text(delta)
        if text:
            return text
        msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        text = _api_reason_text(msg) or _api_reason_text(delta) or _api_reason_text(choice)
        if text:
            return text
    text = _api_gemini_text(payload)
    if text:
        return text
    content = payload.get("content")
    if isinstance(content, list):
        text = _api_message_text({"content": content})
        if text:
            return text
    if isinstance(content, str) and content.strip():
        return content.strip()
    for key in ("output_text", "output", "text", "answer", "result", "message"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, dict):
            text = _api_message_text(val)
            if text:
                return text
            text = _api_reason_text(val)
            if text:
                return text
        if isinstance(val, list):
            text = _api_message_text({"content": val})
            if text:
                return text
    return ""


def _api_parse_json_raw(raw: str):
    text = str(raw or "").strip().lstrip("\ufeff")
    if not text:
        return {}
    if text[:1] in "{[":
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    if "data:" in text:
        return _api_collect_sse(text.splitlines(), None)
    return {}


def _api_read_payload(resp, should_stop):
    ctype = ""
    try:
        ctype = resp.headers.get("Content-Type") or ""
    except Exception:
        ctype = ""
    kind = str(ctype or "").lower()

    def lines(first=None):
        if first is not None:
            yield first
        while True:
            if _stopped(should_stop):
                raise _Stopped()
            row = resp.readline()
            if not row:
                break
            yield _api_decode(row)

    if "event-stream" in kind:
        return _api_collect_sse(lines(), should_stop)
    if _stopped(should_stop):
        raise _Stopped()
    head_raw = resp.readline()
    if not head_raw:
        return {}
    head = _api_decode(head_raw)
    if _api_is_sse_start(head, ""):
        return _api_collect_sse(lines(head), should_stop)
    raw = head + _api_decode(resp.read())
    stripped = raw.lstrip("\ufeff").lstrip()
    if stripped.startswith("data:") or stripped.startswith("event:"):
        return _api_collect_sse(raw.splitlines(), should_stop)
    return _api_parse_json_raw(raw)


def _api_complete(url, key, model, system, user, max_tokens, should_stop, on_progress=None) -> str:
    import urllib.error
    import urllib.request

    if _stopped(should_stop):
        raise _Stopped()
    secret = str(key or "").strip()
    if not secret:
        raise ValueError("先填写密钥")
    remote = str(model or "").strip()
    if not remote:
        raise ValueError("先填写接口模型")
    payload = {
        "model": remote,
        "messages": [
            {"role": "system", "content": system or ""},
            {"role": "user", "content": user or ""},
        ],
        "temperature": 0.4,
        "max_tokens": int(max_tokens),
        "enable_thinking": False,
        "stream": True,
    }
    if "grok" in remote.lower():
        # grok-4.7 思考占用输出额度，8192 会被想完，正文空
        payload["max_tokens"] = max(int(max_tokens), 32768)
        payload.pop("enable_thinking", None)
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        _api_url(url),
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream, application/json",
            "Accept-Encoding": "identity",
            "Connection": "close",
            "Authorization": "Bearer " + secret,
        },
        method="POST",
    )
    try:
        box = {}

        def _call():
            try:
                with urllib.request.urlopen(req, timeout=700) as resp:
                    box["payload"] = _api_read_payload(resp, should_stop)
            except Exception as exc:
                box["err"] = exc

        worker = threading.Thread(target=_call, daemon=True)
        worker.start()
        deadline = time.monotonic() + 700
        while worker.is_alive():
            if _stopped(should_stop):
                raise _Stopped()
            if time.monotonic() >= deadline:
                raise ValueError("接口超时")
            worker.join(0.5)
        if box.get("err") is not None:
            raise box["err"]
        payload = box.get("payload")
    except _Stopped:
        raise
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", "replace")
        except Exception:
            detail = ""
        if secret and secret in detail:
            detail = detail.replace(secret, "")
        msg = ""
        try:
            obj = json.loads(detail)
            err = obj.get("error") if isinstance(obj, dict) else None
            if isinstance(err, dict):
                msg = str(err.get("message") or err.get("msg") or "").strip()
            elif isinstance(err, str):
                msg = err.strip()
        except Exception:
            msg = ""
        if msg:
            raise ValueError(msg[:180]) from e
        detail = re.sub(r"\s+", " ", detail).strip()[:180]
        raise ValueError("接口请求失败：" + (detail or str(e.code))) from e
    except TimeoutError:
        raise ValueError("接口超时")
    except urllib.error.URLError as e:
        reason = getattr(e, "reason", None)
        if isinstance(reason, TimeoutError):
            raise ValueError("接口超时") from e
        raise ValueError("接口请求失败") from e
    except Exception as e:
        if isinstance(e, ValueError) and (str(e).startswith("接口请求失败") or "先填写" in str(e) or str(e) == "接口超时"):
            raise
        raise ValueError("接口请求失败") from e
    if _stopped(should_stop):
        raise _Stopped()
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            detail = str(err.get("message") or err.get("msg") or "").strip()
            if detail:
                raise ValueError(detail[:180])
        elif isinstance(err, str) and err.strip():
            raise ValueError(err.strip()[:180])
    text = _api_extract_text(payload)
    if not text:
        raise ValueError("没有返回文字")
    if on_progress:
        done, total = _progress_counts(text)
        _ping(on_progress, done, total)
    return text


def _stopped(should_stop) -> bool:
    try:
        return bool(should_stop and should_stop())
    except Exception:
        return False


def _chunk_parts(chunk):
    if not isinstance(chunk, dict):
        return "", ""
    choice = (chunk.get("choices") or [{}])[0]
    if not isinstance(choice, dict):
        return "", ""
    delta = choice.get("delta")
    if isinstance(delta, dict):
        return str(delta.get("content") or ""), str(delta.get("reasoning_content") or "")
    return str(choice.get("text") or ""), ""


def _take_chat(llm, chat_kw, should_stop, on_progress) -> str:
    if _stopped(should_stop):
        raise _Stopped()
    kw = dict(chat_kw)
    kw["stream"] = True
    try:
        out = llm.create_chat_completion(**kw)
    except TypeError:
        kw.pop("stream", None)
        kw.pop("enable_thinking", None)
        out = llm.create_chat_completion(**kw)
        if _stopped(should_stop):
            raise _Stopped()
        return _message_text((out.get("choices") or [{}])[0].get("message") if isinstance(out, dict) else {})
    if isinstance(out, dict):
        if _stopped(should_stop):
            raise _Stopped()
        return _message_text((out.get("choices") or [{}])[0].get("message"))
    content = []
    reason = []
    for chunk in out:
        if _stopped(should_stop):
            raise _Stopped()
        piece_c, piece_r = _chunk_parts(chunk)
        if piece_c:
            content.append(piece_c)
        elif piece_r:
            reason.append(piece_r)
        if on_progress and (piece_c or piece_r):
            shown = "".join(content) if content else "".join(reason)
            done, total = _progress_counts(shown)
            try:
                on_progress(done, total)
            except Exception:
                pass
    content_text = "".join(content).strip()
    reason_text = "".join(reason).strip()
    if content_text and ("{" in content_text or "[" in content_text or not reason_text):
        return content_text
    return reason_text or content_text


def _run_llm(path: str, system: str, user: str, think=False, on_progress=None, should_stop=None, narrator=None) -> str:
    try:
        from llama_cpp import Llama
    except Exception as e:
        log.warning("[LazyH3] 文本模型库不可用: %s", e)
        raise ValueError("ComfyUI 里加载不了文本模型") from e
    info = _gguf_info(path)
    think = _as_bool(think)
    n_ctx, max_tokens, budget = _fit_budget(path, system, user, think)
    n_gpu = _gpu_layers(path, info.get("blocks") or 0)
    log.info(
        "[LazyH3] 模型=%s arch=%s nextn=%s 层=%s gpu层=%s ctx=%s 输出=%s 思考=%s",
        os.path.basename(path),
        info.get("arch") or "?",
        info.get("nextn"),
        info.get("blocks"),
        n_gpu,
        n_ctx,
        max_tokens,
        "开" if think else "关",
    )
    mm = None
    try:
        import comfy.model_management as mm
    except Exception:
        mm = None
    if mm is not None:
        try:
            mm.unload_all_models()
            mm.soft_empty_cache()
        except Exception:
            pass
    llm = None
    captured = _CLog()
    try:
        with captured:
            load_kw = {
                "model_path": path,
                "n_gpu_layers": n_gpu,
                "n_ctx": n_ctx,
                "n_batch": 512,
                "verbose": False,
            }
            llm = Llama(**load_kw)
            if not think:
                handler = _no_think_handler(llm)
                if handler is not None:
                    llm.chat_handler = handler
        _missing = object()

        def complete(use_think: bool, system_text=None, user_text=None, progress=_missing) -> str:
            if _stopped(should_stop):
                raise _Stopped()
            sys_text = system if system_text is None else system_text
            raw_user = user if user_text is None else user_text
            hook = on_progress if progress is _missing else progress
            if not use_think:
                sys_text = sys_text.replace(
                    "可以先思考，思考结束后只返回一个 JSON 对象",
                    "不要思考，不要写思考过程。只返回一个 JSON 对象",
                    1,
                )
                raw_user = re.sub(r"^/think\n", "/no_think\n", raw_user, count=1)
            chat_kw = {
                "messages": [
                    {"role": "system", "content": sys_text},
                    {"role": "user", "content": raw_user},
                ],
                "temperature": 0.4,
                "top_p": 0.9,
                "top_k": 40,
                "max_tokens": max_tokens,
                "seed": 1,
                "reasoning_budget": budget if use_think else 0,
            }
            if use_think:
                chat_kw["enable_thinking"] = True
            try:
                return _take_chat(llm, chat_kw, should_stop, hook)
            except _Stopped:
                raise
            except Exception as chat_err:
                log.warning("[LazyH3] 对话生成失败，改用补全: %s", chat_err)
                if _stopped(should_stop):
                    raise _Stopped()
                prompt = (
                    "<|im_start|>system\n" + sys_text + "<|im_end|>\n"
                    "<|im_start|>user\n" + raw_user + "<|im_end|>\n"
                    "<|im_start|>assistant\n"
                )
                out = llm(
                    prompt,
                    max_tokens=max_tokens,
                    temperature=0.4,
                    top_p=0.9,
                    top_k=40,
                    seed=1,
                )
                if _stopped(should_stop):
                    raise _Stopped()
                return str((out.get("choices") or [{}])[0].get("text") or "").strip()

        if narrator:
            text, warn = _narrate_rounds(
                complete,
                narrator.get("story") or "",
                narrator.get("identity") or "",
                narrator.get("scene") or "",
                narrator.get("part") or "",
                narrator.get("cap"),
                should_stop,
                on_progress,
            )
            if isinstance(narrator, dict):
                narrator["warn"] = warn
            text = str(text or "").strip()
        else:
            text = str(complete(think) or "").strip()
            if think and text:
                try:
                    extract_json(text)
                except ValueError:
                    if not _stopped(should_stop):
                        log.warning("[LazyH3] 思考没有分段，改为直接生成")
                        if on_progress:
                            try:
                                on_progress(0, 0)
                            except Exception:
                                pass
                        text = str(complete(False) or "").strip()
        if not text:
            raise ValueError("没有返回文字")
        return text
    except _Stopped:
        raise
    except ValueError as e:
        kept = ("没有返回文字", "先选择", "找不到", "没有返回事件", "没有返回分段", "先填写", "接口请求")
        if any(k in str(e) for k in kept):
            raise
        raise ValueError(_load_fail_text(captured.text, e)) from e
    except Exception as e:
        raise ValueError(_load_fail_text(captured.text, e)) from e
    finally:
        if llm is not None:
            try:
                llm.close()
            except Exception:
                pass
            del llm
        gc.collect()
        try:
            if mm is not None:
                mm.soft_empty_cache()
        except Exception:
            pass


def generate_prompt_text(model_name: str, system: str, user: str, think=False, on_progress=None, should_stop=None, api=None) -> str:
    if api:
        _n, max_tokens, _b = _fit_budget("", system, user, False)
        log.info("[LazyH3] 接口生成 输出=%s", max_tokens)
        with _LLM_LOCK:
            return _api_complete(
                api.get("url"),
                api.get("key"),
                api.get("model"),
                system,
                user,
                max_tokens,
                should_stop,
                on_progress,
            )
    path = _model_path(model_name)
    log.info("[LazyH3] 加载模型生成: %s", os.path.basename(path))
    with _LLM_LOCK:
        return _run_llm(
            path,
            system,
            user,
            think=think,
            on_progress=on_progress,
            should_stop=should_stop,
        )


def generate_narrative(model, pack, api, on_progress, should_stop) -> str:
    story = pack.get("story") or ""
    identity = pack.get("identity") or ""
    scene = pack.get("scene") or ""
    part = pack.get("part") or ""
    cap = pack.get("cap")
    if api:
        def complete(use_think, system_text=None, user_text=None, progress=None):
            _ = use_think
            _n, max_tokens, _b = _fit_budget("", system_text or "", user_text or "", False)
            return _api_complete(
                api.get("url"),
                api.get("key"),
                api.get("model"),
                system_text or "",
                user_text or "",
                max_tokens,
                should_stop,
                progress,
            )

        log.info("[LazyH3] 接口叙事")
        with _LLM_LOCK:
            text, warn = _narrate_rounds(complete, story, identity, scene, part, cap, should_stop, on_progress)
        pack["warn"] = warn
        return text
    path = _model_path(model)
    system = make_system_prompt(False, cap, "叙事")
    user = build_batch_user(story, identity, scene, part, cap, [str(story or "").strip() or "事件"], "")
    narrator = {
        "story": story,
        "identity": identity,
        "scene": scene,
        "part": part,
        "cap": cap,
    }
    log.info("[LazyH3] 加载模型生成: %s", os.path.basename(path))
    with _LLM_LOCK:
        text = _run_llm(path, system, user, False, on_progress, should_stop, narrator)
    pack["warn"] = str(narrator.get("warn") or "")
    return text


def _job_gc() -> None:
    now = time.time()
    with _JOBS_LOCK:
        dead = [key for key, job in _JOBS.items() if now - float(job.get("t") or now) > 1800]
        for key in dead:
            _JOBS.pop(key, None)


def _job_create() -> str:
    _job_gc()
    job_id = uuid.uuid4().hex
    with _JOBS_LOCK:
        _JOBS[job_id] = {"status": "queued", "t": time.time()}
    return job_id


def _job_set(job_id: str, **fields) -> None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            return
        if job.get("cancel") and fields.get("status") in ("queued", "running", "done"):
            fields.pop("status", None)
            fields.pop("text", None)
        job.update(fields)
        if job.get("cancel"):
            job["status"] = "cancelled"
            job["error"] = "已停止"
        job["t"] = time.time()


def _job_view(job_id: str):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            return None
        return {key: value for key, value in job.items() if key not in ("t", "cancel")}


def _job_cancelled(job_id: str) -> bool:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id) or {}
        return bool(job.get("cancel"))


def _free_runtime() -> None:
    gc.collect()
    try:
        import comfy.model_management as mm

        if hasattr(mm, "unload_all_models"):
            mm.unload_all_models()
        if hasattr(mm, "soft_empty_cache"):
            try:
                mm.soft_empty_cache(True)
            except TypeError:
                mm.soft_empty_cache()
    except Exception as e:
        log.warning("[LazyH3] 卸载模型失败: %s", e)
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    gc.collect()


def stop_generation() -> dict:
    global _RUNNING
    with _JOBS_LOCK:
        for job in _JOBS.values():
            if job.get("status") in ("queued", "running"):
                job["cancel"] = True
                job["status"] = "cancelled"
                job["error"] = "已停止"
                job["t"] = time.time()
    running = bool(_RUNNING)
    if not running:
        _free_runtime()
    return {"ok": True, "running": running}


def _job_run(job_id: str, model: str, system: str, user: str, think=False, mode="快节奏", api=None, story_pack=None) -> None:
    global _RUNNING
    if _job_cancelled(job_id):
        _job_set(job_id, status="cancelled", error="已停止", done=0, total=0)
        return
    _RUNNING = True
    _job_set(job_id, status="running", done=0, total=0)
    try:
        def on_progress(done, total):
            _job_set(job_id, status="running", done=int(done or 0), total=int(total or 0))

        warn = ""
        if _mode_name(mode) == "叙事":
            pack = dict(story_pack or {})
            text = generate_narrative(
                model,
                pack,
                api,
                on_progress,
                lambda: _job_cancelled(job_id),
            )
            warn = str(pack.get("warn") or "")
        else:
            text = generate_prompt_text(
                model,
                system,
                user,
                think=think,
                on_progress=on_progress,
                should_stop=lambda: _job_cancelled(job_id),
                api=api,
            )
        done, total = _progress_counts(text)
        if total < done:
            total = done
        if not total:
            total = done
        fields = {"status": "done", "text": text, "done": done, "total": total}
        if warn:
            fields["warn"] = warn
        _job_set(job_id, **fields)
    except _Stopped:
        _job_set(job_id, status="cancelled", error="已停止")
    except Exception as e:
        log.warning("[LazyH3] 生成失败: %s", e)
        _job_set(job_id, status="error", error=str(e))
    finally:
        _RUNNING = False
        if not api:
            _free_runtime()


def ensure_h3_prompt_routes() -> None:
    global _routes_ready
    if _routes_ready:
        return
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception:
        return
    server = getattr(PromptServer, "instance", None)
    if server is None:
        return

    async def build(request):
        try:
            data = await _json_body(request)
            story = data.get("故事文本") or data.get("story") or ""
            mode = _mode_name(data.get("模式"))
            cap = data.get("最长段")
            if cap is None or cap == "":
                cap = _SEGMENT_CAP
            ident = data.get("身份图名") or ""
            scene = data.get("场景图名") or ""
            part = data.get("局部图名") or ""
            if mode == "叙事":
                system = make_system_prompt(False, cap, "叙事")
                user = build_events_user(story, ident, scene, part)
            else:
                system = make_system_prompt(False, cap)
                user = build_user(story, ident, scene, part, False, cap)
            return web.json_response({
                "ok": True,
                "system": system,
                "user": user,
            })
        except Exception as e:
            log.warning("[LazyH3] 提示词组装失败: %s", e)
            return web.json_response({"ok": False, "error": str(e)}, status=400)

    async def check(request):
        try:
            data = await _json_body(request)
            fps = data.get("fps") or _FPS
            ident = data.get("身份图名") or ""
            scene = data.get("场景图名") or ""
            part = data.get("局部图名") or ""
            cap = data.get("最长段")
            if cap is None or cap == "":
                cap = _SEGMENT_CAP
            raw = data.get("raw")
            if raw:
                rows = parse_model_text(raw, ident, scene, part, fps, cap)
            else:
                prepared = prepare_rows(data.get("segments") or [], ident, scene, part, cap)
                rows = annotate_segments(prepared, ident, scene, part, fps, cap)
            return web.json_response({"ok": True, "segments": rows})
        except Exception as e:
            return web.json_response({"ok": False, "error": str(e)}, status=400)

    async def layout(request):
        try:
            data = await _json_body(request)
            planned = plan_layout(data.get("existing") or [], data.get("items") or [], data.get("fps") or _FPS)
            return web.json_response({"ok": True, **planned})
        except Exception as e:
            return web.json_response({"ok": False, "error": str(e)}, status=400)

    async def models(_request):
        return web.json_response({"ok": True, "models": list_llm_models()})

    async def clip_file(request):
        folder = str(request.query.get("folder") or "").strip()
        filename = str(request.query.get("filename") or "").strip()
        try:
            path = clip_file_path(folder, filename)
        except Exception:
            return web.Response(status=404, text="找不到视频")
        return web.FileResponse(path)

    async def clips(request):
        try:
            folder = str(request.query.get("folder") or "").strip()
            if request.method == "POST":
                data = await _json_body(request)
                folder = str(data.get("folder") or data.get("文件夹") or folder or "").strip()
            packed = list_clip_files(folder)
            return web.json_response({"ok": True, **packed})
        except Exception as e:
            return web.json_response({"ok": False, "error": str(e)}, status=400)

    async def generate(request):
        # GET/POST 必须同一函数：热重载按路径换 handler，后登记的查询会把生成盖掉。
        job_id = str(request.query.get("job") or "").strip()
        if request.method.upper() != "POST" or job_id:
            job = _job_view(job_id)
            if not job:
                return web.json_response({"ok": False, "error": "生成已结束"}, status=404)
            return web.json_response({"ok": True, **job})
        try:
            data = await _json_body(request)
            model = str(data.get("模型") or "")
            mode = _mode_name(data.get("模式"))
            api = None
            if _is_api_model(model):
                api = {
                    "key": str(data.get("密钥") or "").strip(),
                    "url": str(data.get("接口") or "").strip(),
                    "model": str(data.get("接口模型") or "").strip(),
                }
                if not api["key"]:
                    raise ValueError("先填写密钥")
                if not api["url"]:
                    raise ValueError("先填写接口")
                if not api["model"]:
                    raise ValueError("先填写接口模型")
            else:
                _model_path(model)
            cap = data.get("最长段")
            if cap is None or cap == "":
                cap = _SEGMENT_CAP
            ident = data.get("身份图名") or ""
            scene = data.get("场景图名") or ""
            part = data.get("局部图名") or ""
            story = data.get("故事文本") or ""
            system = make_system_prompt(False, cap, mode)
            if mode == "叙事":
                user = build_events_user(story, ident, scene, part)
            else:
                user = build_user(story, ident, scene, part, False, cap)
            story_pack = {
                "story": story,
                "identity": ident,
                "scene": scene,
                "part": part,
                "cap": cap,
            }
            job_id = _job_create()
            threading.Thread(
                target=_job_run,
                args=(job_id, model, system, user, False, mode, api, story_pack),
                daemon=True,
            ).start()
            return web.json_response({"ok": True, "job": job_id})
        except Exception as e:
            log.warning("[LazyH3] 生成失败: %s", e)
            return web.json_response({"ok": False, "error": str(e)}, status=400)

    async def stop(_request):
        try:
            return web.json_response(stop_generation())
        except Exception as e:
            log.warning("[LazyH3] 停止生成失败: %s", e)
            return web.json_response({"ok": False, "error": str(e)}, status=400)

    async def clear_videos(request):
        try:
            data = await _json_body(request)
            folder = str(data.get("folder") or data.get("文件夹") or "").strip()
            packed = clear_clip_files(folder)
            return web.json_response({"ok": True, **packed})
        except Exception as e:
            log.warning("[LazyH3] 清除视频失败: %s", e)
            return web.json_response({"ok": False, "error": str(e)}, status=400)

    routes = server.routes
    for method, path, handler in (
        ("post", "/lazy/h3_prompt/build", build),
        ("post", "/lazy/h3_prompt/check", check),
        ("post", "/lazy/h3_prompt/layout", layout),
        ("post", "/lazy/h3_prompt/generate", generate),
        ("get", "/lazy/h3_prompt/generate", generate),
        ("post", "/lazy/h3_prompt/stop", stop),
        ("get", "/lazy/h3_prompt/models", models),
        ("get", "/lazy/h3_prompt/clip", clip_file),
        ("get", "/lazy/h3_prompt/clips", clips),
        ("post", "/lazy/h3_prompt/clips", clips),
        ("post", "/lazy/h3_prompt/clear_videos", clear_videos),
    ):
        try:
            getattr(routes, method)(path)(handler)
        except Exception as e:
            log.info("[LazyH3] 提示词路由已在: %s (%s)", path, e)

    app = getattr(server, "app", None)
    if app is not None:
        router = app.router
        app_frozen = getattr(app, "_frozen", False)
        router_frozen = getattr(router, "_frozen", False)
        app._frozen = False
        router._frozen = False
        try:
            gen_path = "/lazy/h3_prompt/generate"
            for live_path in (gen_path, "/api" + gen_path):
                seen = set()
                try:
                    resources = list(getattr(router, "_resources", []) or [])
                except Exception:
                    resources = []
                for resource in resources:
                    resource_path = getattr(resource, "_path", None) or getattr(resource, "canonical", None)
                    if resource_path != live_path:
                        continue
                    try:
                        route_objs = list(resource)
                    except Exception:
                        continue
                    for route_obj in route_objs:
                        if hasattr(route_obj, "_handler"):
                            route_obj._handler = generate
                            seen.add(str(getattr(route_obj, "method", "")).upper())
                for method_up in ("GET", "POST"):
                    if method_up in seen:
                        continue
                    try:
                        router.add_route(method_up, live_path, generate)
                    except Exception:
                        pass
        finally:
            app._frozen = app_frozen
            router._frozen = router_frozen
    _routes_ready = True


class LazyH3Prompt:
    """导演台旁边的提示词节点。不进采样链。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "故事文本": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "故事文本。",
                }),
                "身份图名": ("STRING", {
                    "default": "",
                    "tooltip": "身份图名。",
                }),
                "场景图名": ("STRING", {
                    "default": "",
                    "tooltip": "场景图名。",
                }),
                "局部图名": ("STRING", {
                    "default": "",
                    "tooltip": "局部图名。",
                }),
                "模型": (list_llm_models(), {
                    "tooltip": "模型。",
                }),
                "模式": (["快节奏", "叙事"], {
                    "default": "快节奏",
                    "tooltip": "模式。",
                }),
                "执行生成": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "执行生成。",
                }),
                "检查数据": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "检查数据。",
                }),
            },
            "optional": {
                "模型结果": ("STRING", {
                    "default": "",
                    "forceInput": True,
                    "tooltip": "模型结果。",
                }),
                "文件夹": ("STRING", {
                    "default": "",
                    "tooltip": "文件夹。",
                }),
                "最长段": ("INT", {
                    "default": 10,
                    "min": 1,
                    "max": 10,
                    "step": 1,
                    "tooltip": "最长段。",
                }),
                "密钥": ("STRING", {
                    "default": "",
                    "tooltip": "密钥。",
                }),
                "接口": ("STRING", {
                    "default": "",
                    "tooltip": "接口。",
                }),
                "接口模型": ("STRING", {
                    "default": "",
                    "tooltip": "接口模型。",
                }),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("系统提示词", "用户提示词")
    FUNCTION = "run"
    CATEGORY = "Lazy"
    OUTPUT_NODE = True
    DESCRIPTION = "H3 提示词。"

    def run(
        self,
        故事文本="",
        身份图名="",
        场景图名="",
        局部图名="",
        模型="无",
        模式="快节奏",
        执行生成=False,
        检查数据="",
        模型结果="",
        文件夹="",
        最长段=10,
        密钥="",
        接口="",
        接口模型="",
    ):
        mode = _mode_name(模式)
        system = make_system_prompt(False, 最长段, mode)
        if mode == "叙事":
            user = build_events_user(故事文本, 身份图名, 场景图名, 局部图名)
        else:
            user = build_user(故事文本, 身份图名, 场景图名, 局部图名, False, 最长段)
        if _as_bool(执行生成):
            api = None
            if _is_api_model(模型):
                api = {"key": 密钥, "url": 接口, "model": 接口模型}
            if mode == "叙事":
                pack = {
                    "story": 故事文本,
                    "identity": 身份图名,
                    "scene": 场景图名,
                    "part": 局部图名,
                    "cap": 最长段,
                }
                shown = generate_narrative(模型, pack, api, None, None)
            else:
                shown = generate_prompt_text(模型, system, user, think=False, api=api)
        else:
            shown = 模型结果 if isinstance(模型结果, str) else ("" if 模型结果 is None else str(模型结果))
        return {"ui": {"text": [shown]}, "result": (system, user)}


def self_check() -> None:
    assert snap_frames(5) == 124
    assert snap_frames(8) == 192
    assert snap_frames(10) == 243
    assert track_seconds(124) == 5.17
    assert track_seconds(192) == 8
    assert track_seconds(243) == 10.13
    # 同样近时取较长：107 与 124 的中点两侧，116 更靠近 124
    assert _nearest_grid(116) == 124
    assert "non_diegetic_music: N/A" in SYSTEM_PROMPT
    assert "Character @" in SYSTEM_PROMPT
    assert "For the target video" in SYSTEM_PROMPT
    assert "不超过10秒" in SYSTEM_PROMPT
    assert "建议生成" in SYSTEM_PROMPT

    user = build_user("走路", "@<叶蓉>", "马路", "")
    assert user.startswith("/no_think")
    assert "身份图名：@<叶蓉>" in user
    assert "场景图名：@<马路>" in user
    assert "局部图名：无" in user
    assert "走路" in user
    assert "全部切成" in user
    assert "禁止写 @<身份图>" in user
    assert make_system_prompt(False) == make_system_prompt(True)
    think_user = build_user("走路", "@<叶蓉>", "马路", "", True)
    assert think_user.startswith("/think")
    assert "/no_think" not in think_user
    assert "一个镜头 = 一段" not in SYSTEM_PROMPT
    assert "必须把下一镜写进同一段" in SYSTEM_PROMPT
    assert "[Shot 2]" in SYSTEM_PROMPT
    assert "不超过10秒" in make_system_prompt(False, 5)
    assert "不超过10秒" in make_system_prompt(False, 99)
    assert _cap_seconds(0) == 1
    assert _cap_seconds("5") == 5
    assert _cap_seconds(15) == 10
    assert "最长 10 秒" in build_user("走路", "", "", "", False, 10)
    narr = make_system_prompt(False, 10, "叙事")
    assert narr == make_system_prompt(False, 10)
    assert "non_diegetic_music: N/A" in narr
    assert "必须把下一镜写进同一段" in narr
    batch_user = build_batch_user("走路", "叶蓉", "马路", "", 10, ["抬脚", "落地"], "抬着")
    assert batch_user.startswith("/no_think")
    assert "上一段承接：抬着" in batch_user
    assert "1. 抬脚" in batch_user
    assert _event_list({"events": [" 走 ", {"text": "停"}]}) == ["走", "停"]
    kept, moved = _drop_covered(["a", "b", "c"], [1, 3])
    assert kept == ["b"] and moved
    kept, moved = _drop_covered(["a"], [])
    assert kept == ["a"] and moved is False
    assert _api_url("https://api.example.com/v1") == "https://api.example.com/v1/chat/completions"
    assert _api_url("https://api.example.com/v1/chat/completions") == "https://api.example.com/v1/chat/completions"
    assert _api_url("api.example.com") == "https://api.example.com/v1/chat/completions"
    assert _api_url("通义千问") == _API_PRESETS["通义千问"]
    assert _api_url("Grok") == _API_PRESETS["Grok"]
    assert _api_url("GPT").endswith("/chat/completions")
    assert len(_API_PRESETS) >= 20
    try:
        _api_url("")
        raise AssertionError("空接口应拒绝")
    except ValueError as e:
        assert "接口" in str(e)
    calls = {"n": 0}

    def _fake_complete(use_think, system_text=None, user_text=None, progress=None):
        _ = (use_think, system_text, progress)
        calls["n"] += 1
        if calls["n"] == 1:
            return json.dumps({"events": ["抬脚", "落地", "说话", "停下", "回头"]}, ensure_ascii=False)
        if "1. 抬脚" in (user_text or ""):
            return json.dumps({
                "count": 2,
                "covered": [1, 2],
                "done": False,
                "segments": [
                    {"seconds": 4, "prompt": "a", "zh": "抬脚", "next": "脚抬着"},
                    {"seconds": 4, "prompt": "b", "zh": "落地", "next": "站住"},
                ],
            }, ensure_ascii=False)
        if "1. 说话" in (user_text or ""):
            assert "上一段承接：站住" in user_text
            return json.dumps({
                "count": 3,
                "covered": [1, 2, 3],
                "done": True,
                "segments": [
                    {"seconds": 4, "prompt": "c", "zh": "说话", "next": "说完"},
                    {"seconds": 4, "prompt": "d", "zh": "停下", "next": "停住"},
                    {"seconds": 4, "prompt": "e", "zh": "回头", "next": "回头"},
                ],
            }, ensure_ascii=False)
        raise AssertionError("意外的批次")

    packed, warn = _narrate_rounds(_fake_complete, "故事", "", "", "", 10, None, None)
    parsed = json.loads(packed)
    assert [row["prompt"] for row in parsed["segments"]] == ["a", "b", "c", "d", "e"]
    assert warn == ""
    assert calls["n"] == 3
    stall_n = {"n": 0}

    def _stall_complete(use_think, system_text=None, user_text=None, progress=None):
        _ = (use_think, system_text, user_text, progress)
        stall_n["n"] += 1
        if stall_n["n"] == 1:
            return json.dumps({"events": ["甲", "乙"]}, ensure_ascii=False)
        return json.dumps({
            "count": 1,
            "segments": [{"seconds": 4, "prompt": "x" + str(stall_n["n"]), "zh": "甲", "next": "仍在"}],
        }, ensure_ascii=False)

    stalled, stall_warn = _narrate_rounds(_stall_complete, "故事", "", "", "", 10, None, None)
    assert "还有" in stall_warn
    assert len(json.loads(stalled)["segments"]) == 2
    assert LazyH3Prompt.OUTPUT_NODE is True

    raw = """<think>先想一下</think>
```json
{"segments":[{"seconds":8,"prompt":"Character @<叶蓉> is in scene @<马路>. until 00:08.000","zh":"（0-3秒）走（4-8秒）停","next":"停住"}]}
```"""
    rows = parse_model_text(raw, "叶蓉", "马路", "")
    assert rows[0]["frames"] == 192
    assert rows[0]["issues"] == []
    try:
        extract_json("用户要求把整个故事切成 H3 段，一次返回全部 segments。只返回 JSON。我需要先读完故事")
        raise AssertionError("纯说明应拒绝")
    except ValueError as e:
        assert str(e) == "没有返回分段"
    fixed = prepare_rows([{
        "seconds": 12,
        "prompt": "A woman stands in wind.",
        "zh": "站着",
        "next": "继续",
    }], "叶蓉", "马路", "", 10)
    assert fixed[0]["seconds"] == 10
    assert "Character @<叶蓉> is in scene @<马路>." in fixed[0]["prompt"]
    assert "until 00:10.000" in fixed[0]["prompt"]
    checked = annotate_segments(fixed, "叶蓉", "马路", "")
    assert "缺 Character @" not in checked[0]["issues"]
    assert "秒数与最后一镜不一致" not in checked[0]["issues"]
    assert "超过 10 秒" not in checked[0]["issues"]
    plain = annotate_segments([{
        "seconds": 4,
        "prompt": "A person stands. This shot holds until 00:04.000",
        "zh": "站着",
    }], "", "", "")
    assert plain[0]["issues"] == []
    multi = prepare_rows([{
        "seconds": 8,
        "prompt": (
            "For the target video, at 0.00 seconds into the target video, @<叶蓉> is used only for identity.\n"
            "integrated_multimodal_description: [Shot 1] Live-action. Character @<叶蓉> is in scene @<马路>. She lifts a hand. This shot holds until 00:03.000.\n"
            "[Shot 2] At 00:03.000, the camera cuts to her hand lowered. This shot holds until 00:08.000.\n"
            "overall_soundscape: wind.\n"
            "non_diegetic_music: N/A"
        ),
        "zh": "抬手再放下",
        "next": "手放下",
    }], "叶蓉", "马路", "", 10)
    assert len(multi) == 1
    assert "[Shot 1]" in multi[0]["prompt"] and "[Shot 2]" in multi[0]["prompt"]
    assert multi[0]["seconds"] == 8
    assert "At 00:03.000" in multi[0]["prompt"]
    assert "until 00:08.000" in multi[0]["prompt"]
    assert multi[0]["zh"] == "抬手再放下"
    assert "overall_soundscape" in multi[0]["prompt"]
    farm = parse_model_text(
        '{"count":1,"segments":[{"seconds":6,"prompt":"For the target video, at 0.00 seconds into the target video, @<秀兰> is used only for the character\'s identity, face structure, hair, body and full outfit including shoes, not for standing pose or expression; @<农田> is used only for the scene space, lighting and key props; @<牛> is used only for the prop: body, color and scale.\\nintegrated_multimodal_description: [Shot 1] Live-action, cinematic. Character @<秀兰> is in scene @<农田>. @<牛> pulls the plow. This shot holds until 00:06.000.\\noverall_soundscape: soil.\\nnon_diegetic_music: N/A","zh":"6秒，@<秀兰>在@<农田>牵@<牛>耕地","next":"继续耕地"}]}',
        "",
        "",
        "",
    )
    assert len(farm) == 1
    assert "@<秀兰>" in farm[0]["prompt"] and "@<农田>" in farm[0]["prompt"] and "@<牛>" in farm[0]["prompt"]
    assert "@<身份图>" not in farm[0]["prompt"]
    assert "耕地" in farm[0]["zh"]
    assert farm[0]["issues"] == []
    body = """整条片子不要进提示词。
（0-1秒）这段秒数表不要进提示词。

第1段：门口。建议生成9秒。
（0-3秒）坐着
（4-9秒）站起
```
textFor the target video, at 0.00 seconds into the target video, @<小雨> is used only for identity.
integrated_multimodal_description: [Shot 1] Live-action. Character @<小雨> is in scene @<咖啡厅门口桌>. (S2) speaks Mandarin Chinese only, not English, and says: <d>[Chinese] 我把你当兄弟。</d> [Shot 2] At 00:04.000, the camera cuts to her standing. This shot holds until 00:09.000.
overall_soundscape: cafe.
non_diegetic_music: N/A
```
这是第3段：不要切开
中文对照：小雨坐下又站起。
这是第1段（请生成9秒，本段内部0-9秒）。下一段从0秒重来，应从[小雨已站起]接着。

第2段：结束。建议生成7秒。
（7秒）摸孩子
For the target video, at 0.00 seconds into the target video, @<林晓> is used only for identity.
integrated_multimodal_description: [Shot 1] Live-action. Character @<林晓> is in scene @<客厅沙发>. He nods. [Shot 2] At 00:07.000, the camera cuts to a touch. This shot holds until 00:07.000.
overall_soundscape: room.
non_diegetic_music: N/A
中文对照：林晓点头后小雨摸孩子。
这是第2段（请生成7秒，本段内部0-7秒）。全片结束。
"""
    lined = parse_model_text(body, "", "", "")
    assert len(lined) == 2
    assert lined[0]["seconds"] == 9
    assert lined[0]["prompt"].startswith("For the target video")
    assert "textFor" not in lined[0]["prompt"]
    assert "```" not in lined[0]["prompt"]
    assert "（0-3秒）" not in lined[0]["prompt"]
    assert "整条片子" not in lined[0]["prompt"]
    assert "不要切开" not in lined[0]["prompt"]
    assert "<d>[Chinese] 我把你当兄弟。</d>" in lined[0]["prompt"]
    assert lined[0]["zh"] == "小雨坐下又站起。"
    assert lined[0]["next"] == "[小雨已站起]"
    assert lined[0]["issues"] == []
    assert lined[1]["seconds"] == 7
    assert "At 00:07.000" in lined[1]["prompt"]
    assert "until 00:07.000" in lined[1]["prompt"]
    assert lined[1]["next"] == "全片结束"
    assert lined[1]["zh"] == "林晓点头后小雨摸孩子。"
    assert "（7秒）" not in lined[1]["prompt"]
    by_for = """For the target video, at 0.00 seconds into the target video, A stays.
integrated_multimodal_description: [Shot 1] Live-action. Character @<甲> is in scene @<路>. This shot holds until 00:04.000.
non_diegetic_music: N/A
中文对照：走路。
这是第1段（请生成4秒）。应从[停住]接着。
For the target video, at 0.00 seconds into the target video, B stops.
integrated_multimodal_description: [Shot 1] Live-action. Character @<甲> is in scene @<路>. This shot holds until 00:05.000.
non_diegetic_music: N/A
中文对照：停下。
这是第2段（请生成5秒）。应从[离开]接着。
"""
    split_for = parse_model_text(by_for, "", "", "")
    assert len(split_for) == 2
    assert [row["seconds"] for row in split_for] == [4, 5]
    assert split_for[0]["zh"] == "走路。"
    assert split_for[0]["next"] == "[停住]"
    assert split_for[1]["next"] == "[离开]"
    assert split_for[0]["issues"] == []
    until_only = """For the target video, at 0.00 seconds into the target video, C waits.
integrated_multimodal_description: [Shot 1] Live-action. This shot holds until 00:06.000.
non_diegetic_music: N/A
中文对照：等。
"""
    only = parse_model_text(until_only, "", "", "")
    assert len(only) == 1
    assert only[0]["seconds"] == 6
    assert only[0]["zh"] == "等。"
    assert only[0]["next"] == ""
    assert _progress_counts('{"count":6,"segments":[{"seconds":2,"prompt":"a"},{"seconds":3,"prompt":"b"}') == (2, 6)

    bad = annotate_segments([{
        "seconds": 8,
        "prompt": "A woman says: \"Hello\" until 00:05.000",
        "zh": "（0-3秒）走（3-6秒）停",
    }], "叶蓉", "马路", "手")
    issues = bad[0]["issues"]
    assert "缺 Character @" in issues
    assert "台词被翻成英文" in issues
    assert "秒数首尾重叠" in issues
    assert "秒数与最后一镜不一致" in issues
    assert "未写身份图" in issues
    assert "未写局部图" in issues

    long = annotate_segments([{
        "seconds": 12,
        "prompt": "Character @<叶蓉> is in scene @<马路>. This shot holds until 00:12.000",
        "zh": "（0-12秒）走",
    }])
    assert "超过 10 秒" in long[0]["issues"]
    assert long[0]["frames"] == 294
    assert snap_frames(20) == 362
    zh_ok = annotate_segments([{
        "seconds": 8,
        "prompt": "Character @<叶蓉> is in scene @<马路>. (S1) speaks Mandarin Chinese only, not English, and says: <d>[Chinese] 你好。</d> This shot holds until 00:08.000",
        "zh": "（0-8秒）说你好",
    }], "叶蓉", "马路", "")
    assert zh_ok[0]["issues"] == []

    laid = plan_layout([], [
        {"seconds": 5, "prompt": "a"},
        {"seconds": 8, "prompt": "b"},
        {"seconds": 10, "prompt": "c"},
    ])
    assert [s["length"] for s in laid["segments"]] == [124, 192, 243]
    assert [s["start"] for s in laid["segments"]] == [0, 124, 316]
    assert laid["total_frames"] == 316 + 243
    ten = plan_layout([], [{"seconds": 8, "prompt": str(i)} for i in range(10)])
    assert len(ten["segments"]) == 10
    assert ten["segments"][9]["start"] == 192 * 9
    fallback = plan_layout([], [{"seconds": 0, "prompt": "a"}])
    assert fallback["segments"][0]["length"] == 124
    framed = plan_layout([], [{"seconds": 8, "prompt": "a", "frames": 200}])
    assert framed["segments"][0]["length"] == 200
    truncated = '{"segments":[{"seconds":5,"prompt":"one","zh":"一","next":"x"},{"seconds":8,"prompt":"two"'
    rec = extract_json(truncated)
    assert rec["segments"][0]["prompt"] == "one"
    assert len(rec["segments"]) == 1

    after = plan_layout(
        [
            {"type": "text", "start": 0, "length": 80},
            {"type": "image", "start": 0, "length": 40},
            {"type": "video", "start": 10, "length": 20},
        ],
        [{"seconds": 5, "prompt": "hello"}],
    )
    assert after["segments"][0]["start"] == 40
    assert after["segments"][0]["length"] == 124
    assert plan_layout([], [{"seconds": 5, "prompt": "  a  "}])["segments"][0]["prompt"] == "a"
    only_text = plan_layout(
        [{"type": "text", "start": 0, "length": 100}],
        [{"seconds": 5, "prompt": "a"}],
    )
    assert only_text["segments"][0]["start"] == 0
    assert plan_layout(
        [{"type": "image", "start": 0, "length": 40.2}],
        [{"seconds": 5, "prompt": "a"}],
    )["segments"][0]["start"] == 41
    try:
        plan_layout([], [{"seconds": 5, "prompt": "   "}])
        raise AssertionError("空白提示词不应填入")
    except ValueError:
        pass

    import tempfile

    td = tempfile.mkdtemp()
    open(os.path.join(td, "a.gguf"), "w", encoding="utf-8").close()
    open(os.path.join(td, "mmproj-x.gguf"), "w", encoding="utf-8").close()
    open(os.path.join(td, "b.gguf.part00.tmp"), "w", encoding="utf-8").close()
    sub = os.path.join(td, "sub")
    os.makedirs(sub)
    open(os.path.join(sub, "c.gguf"), "w", encoding="utf-8").close()
    assert scan_llm_files(td) == ["a.gguf", "sub/c.gguf"]
    assert scan_llm_files(os.path.join(td, "missing")) == []

    clip_td = tempfile.mkdtemp()
    open(os.path.join(clip_td, "1.mp4"), "wb").write(b"0" * 80)
    open(os.path.join(clip_td, "1_补帧.mp4"), "wb").write(b"0" * 80)
    open(os.path.join(clip_td, "2_超分.mp4"), "wb").write(b"0" * 80)
    open(os.path.join(clip_td, "note.txt"), "w", encoding="utf-8").close()
    clips = scan_clip_dir(clip_td, "demo")
    assert [c["index"] for c in clips] == [1, 2]
    assert clips[0]["filename"] == "1_补帧.mp4"
    assert clips[1]["filename"] == "2_超分.mp4"
    assert clips[0]["subfolder"] == "demo"
    assert clips[0]["size"] == 80
    assert clips[0]["mtime"] > 0
    assert clip_preview_name("1_补帧.mp4") == "1_补帧.mp4"
    try:
        clip_preview_name("../1.mp4")
        raise AssertionError("越界文件名应拒绝")
    except FileNotFoundError:
        pass
    assert _clip_index_and_rank("3_脸修.mp4") == (3, 1)
    assert _clip_index_and_rank("4_超分补帧.mp4") == (4, 3)
    assert _clip_index_and_rank("x.mp4") is None
    assert _safe_folder_name("a/b") == "a_b"

    types = LazyH3Prompt.INPUT_TYPES()
    required = types["required"]
    assert "文件夹" in types["optional"]
    assert "模型地址" not in required
    assert "模型名" not in required
    assert "模型" in required
    assert "深度思考" not in required
    assert required["模式"][0] == ["快节奏", "叙事"]
    assert required["模式"][1]["default"] == "快节奏"
    assert "密钥" in types["optional"]
    assert "接口" in types["optional"]
    assert "接口模型" in types["optional"]
    assert types["optional"]["最长段"][1]["default"] == 10
    assert types["optional"]["最长段"][1]["max"] == 10
    assert required["执行生成"][1]["default"] is False
    names = list(required["模型"][0])
    assert names[0] == "无"
    assert "API" in names
    assert _as_bool("false") is False
    assert _as_bool("true") is True
    assert _as_bool(False) is False
    assert _message_text({"content": "{\"a\":1}", "reasoning_content": "think"}) == "{\"a\":1}"
    assert _message_text({"content": "", "reasoning_content": "only"}) == "only"
    assert _api_message_text({"content": "角色在走路", "reasoning_content": "先想" * 30}) == "角色在走路"
    assert _api_message_text({"content": "", "reasoning_content": "{" * 40}) == ""
    assert _api_message_text({"content": None, "reasoning_content": "only"}) == ""
    assert _api_extract_text({"choices": [{"message": {"content": "角色在走路", "reasoning_content": "先想"}}]}) == "角色在走路"
    assert _api_extract_text({"choices": [{"message": {"content": "", "reasoning_content": "角色在走路"}}]}) == "角色在走路"
    assert _api_extract_text({"data": {"choices": [{"message": {"content": "角色在走路"}}]}}) == "角色在走路"
    assert _api_extract_text({"candidates": [{"content": {"parts": [{"text": "角色在走路"}]}}]}) == "角色在走路"
    assert _api_extract_text({"content": [{"type": "text", "text": "角色在走路"}]}) == "角色在走路"
    sse = (
        'data: {"choices":[{"delta":{"content":"{\\"a\\":"}}]}\n'
        'data: {"choices":[{"delta":{"content":"1}"}}]}\n'
        "data: [DONE]\n"
    )
    assert _api_extract_text(_api_collect_sse(sse.splitlines(), None)) == "{\"a\":1}"
    sse_reason = (
        'data: {"choices":[{"delta":{"reasoning_content":"先想{x}"}}]}\n'
        'data: {"choices":[{"delta":{"content":"{\\"a\\":"}}]}\n'
        'data: {"choices":[{"delta":{"content":"1}"}}]}\n'
        "data: [DONE]\n"
    )
    assert _api_extract_text(_api_collect_sse(sse_reason.splitlines(), None)) == "{\"a\":1}"
    joined = _api_message_text({
        "content": [
            {"type": "text", "text": "{\"a\":"},
            {"type": "reasoning", "text": "不要这段"},
            "1}",
        ],
        "reasoning_content": "think",
    })
    assert joined == "{\"a\":1}"
    assert "type" not in joined and "不要这段" not in joined
    try:
        _model_path("无")
        raise AssertionError("未选模型应拒绝")
    except ValueError as e:
        assert "先选择" in str(e)
    try:
        _model_path("../secret.gguf")
        raise AssertionError("越界路径应拒绝")
    except ValueError as e:
        assert "找不到" in str(e)

    job_id = _job_create()
    assert _job_view(job_id)["status"] == "queued"
    _job_set(job_id, status="done", text="hello")
    assert _job_view(job_id)["text"] == "hello"
    with _JOBS_LOCK:
        _JOBS.pop(job_id, None)

    assert "MTP" in _load_fail_text("llama_model_load: error loading model: missing tensor 'blk.64.ssm_conv1d.weight'", ValueError("Failed to load model from file: x.gguf"))
    assert "MTP" in _load_fail_text("done_getting_tensors: wrong number of tensors; expected 866, got 851", ValueError("Failed to load"))
    assert "模型缺张量：blk.1.attn_q.weight" in _load_fail_text("missing tensor 'blk.1.attn_q.weight'", ValueError("x"))
    try:
        sample = os.path.join(_llm_root(), "Qwen3.8-27B-Q4_K_M.gguf")
        if os.path.isfile(sample):
            meta = _gguf_info(sample)
            assert meta["arch"] == "qwen35"
            assert int(meta["nextn"]) == 1
            assert int(meta["blocks"]) == 65
    except Exception:
        pass
    print("ok")


if __name__ == "__main__":
    self_check()
