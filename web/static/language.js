const chinese = new Map(Object.entries({
  'Rehab Motion Lab · Move Better. Recover Smarter.': '康复动作实验室 · 改善动作，科学康复',
  'Explore movement with video pose analysis and an experimental LSTM reference comparison.': '通过视频姿态分析和实验性的 LSTM 参考对比，了解自己的动作。',
  'Skip to video upload': '跳转到视频上传',
  'Rehab Motion Lab home': '康复动作实验室首页',
  'Rehab Motion Lab': '康复动作实验室',
  'Move Better. Recover Smarter.': '改善动作，科学康复',
  'Main navigation': '主导航',
  'See it in action': '查看演示',
  'How it works': '使用方法',
  'Analyze a video': '分析视频',
  'MOVEMENT INSIGHTS, MADE PERSONAL': '了解自己的动作',
  'Safer rehab guidance,': '更安心的康复指导，',
  'right at home.': '在家就能使用。',
  'Your movement. Your chosen reference. Compare exercise videos, explore joint angles, and see movement differences clearly—all from one simple workspace.': '上传自己的动作视频，选择参考视频。在同一个页面对比练习视频、查看关节角度，清楚了解动作差异。',
  'Analyze a Movement': '分析动作',
  'Watch the Demo': '观看演示',
  'Research prototype · Reference comparison, not a clinical assessment': '研究原型 · 仅供参考对比，不用于临床评估',
  'TWO VIDEOS. ONE CLEARER PICTURE.': '两段视频，看清动作差异',
  'Illustrative preview': '效果示意',
  'Two adults performing seated rehabilitation exercises side by side, with pose tracking and illustrative joint-angle monitoring results.': '两位成人并排做坐姿康复动作，画面展示了姿态追踪和关节角度监测的示例结果。',
  'See the difference in motion.': '看清动作差异',
  'Joint angles · Side-by-side playback · Deviation timeline': '关节角度 · 并排播放 · 偏差时间线',
  'Compare your videos': '对比你的视频',
  'Use videos you already have': '使用已有的视频',
  'See movement side by side': '并排查看动作',
  'Explore measurable differences': '查看可量化的差异',
  'THE PROGRAM IN PRACTICE': '实际演示',
  'A movement. A reference.': '一个动作，一段参考视频。',
  'A new perspective.': '换个角度看动作。',
  'See a real quadruped exercise compared with a reference recording. The timeline shows where the LSTM model detects different movement patterns.': '观看实际录制的四点跪姿练习与参考视频的对比。时间线标出 LSTM 模型检测到动作模式差异的位置。',
  'Recorded analysis': '分析录像',
  'QUADRUPED EXERCISE': '四点跪姿练习',
  'Example LSTM analysis, showing reference and reviewed movement': 'LSTM 分析示例，展示参考动作和待分析动作',
  'The example recording is not installed on this server. You can still upload a video below.': '此服务器未安装示例录像，你仍可在下方上传视频。',
  'Reference + movement + LSTM timeline': '参考视频 + 动作视频 + LSTM 时间线',
  'Research demonstration': '研究演示',
  'WHAT YOU’RE SEEING': '如何解读',
  'Patterns across time,': '观察连续的动作，',
  'not just one frame.': '而非单帧画面。',
  'The model looks at sequences of joint angles and angular velocity to compare the recording with its learned reference.': '模型通过关节角度和角速度的序列，将录制的动作与从参考视频中学到的模式进行比较。',
  'movement windows': '动作时间窗口',
  'joint-angle features': '关节角度特征',
  'Different doesn’t mean incorrect. This prototype measures reference similarity, not movement safety or rehabilitation quality.': '动作有差异并不代表动作错误。此原型仅衡量与参考动作的相似程度，不评估动作安全性或康复质量。',
  'YOUR TURN': '开始分析',
  'Put your movement in focus.': '看看你的动作。',
  'Upload your movement and a reference video. We’ll compare their movement patterns and show where they differ.': '上传你的动作视频和一段参考视频。系统会比较动作模式，并显示两者的差异。',
  'Choose your movement video': '选择你的动作视频',
  'Drop your video here': '将动作视频拖到这里',
  'or': '或',
  'browse files': '浏览文件',
  'MP4, MOV or AVI · Up to 250 MB': '支持 MP4、MOV 或 AVI · 最大 250 MB',
  'Choose exercise video': '选择练习视频',
  'Choose your reference video': '选择你的参考视频',
  'Drop your reference video here': '将参考视频拖到这里',
  'Choose reference video': '选择参考视频',
  'Use the same exercise and a similar camera angle and frame rate. Reference: at least 214 frames (8 seconds at 30 fps). Your movement: at least 64 frames (3 seconds at 30 fps).': '请选择相同的练习，并尽量使用相近的拍摄角度和帧率。参考视频至少 214 帧（30 帧/秒下建议录制 8 秒），动作视频至少 64 帧（30 帧/秒下建议录制 3 秒）。',
  'Choose your analysis': '选择分析方式',
  'Analysis method': '分析方式',
  'Compare two videos with LSTM': '使用 LSTM 对比两段视频',
  'Full-body joint angles': '全身关节角度',
  'Wrist movement': '手腕动作',
  'YOLO joint angles': '使用 YOLO 测量关节角度',
  'Upload both videos. A new LSTM learns from your reference recording and measures how your movement differs over time.': '上传两段视频。新的 LSTM 模型会从参考视频中学习，并测量动作随时间变化的差异。',
  'Analyze video': '分析视频',
  'Processed on this computer. Uploads and results stay in the local project folder.': '视频在这台电脑上处理。上传的视频和分析结果均保存在本地项目文件夹中。',
  'YOUR ANALYSIS': '你的分析结果',
  'READY WHEN YOU ARE': '等待上传',
  'A little movement.': '做个小动作，',
  'A lot to discover.': '看看有哪些发现。',
  'Your annotated video, angle charts, and measurements will appear here.': '带标注的视频、角度图表和测量数据将在这里显示。',
  'Pose tracking': '姿态追踪',
  'Angle timelines': '角度时间线',
  'CSV exports': '导出 CSV',
  'Uploading your video…': '正在上传视频…',
  'Keep this page open while your upload completes.': '上传期间请保持此页面打开。',
  'Analysis runs one video at a time. Longer videos may take a few minutes.': '系统会逐个处理视频。较长的视频可能需要几分钟。',
  'Your annotated movement video': '带标注的动作视频',
  'LSTM deviation over time against the uploaded reference': '相对于上传参考视频的 LSTM 偏差时间线',
  'Joint angles over the uploaded video timeline': '上传视频中的关节角度时间线',
  'Joint measurements': '关节测量数据',
  'Joint': '关节',
  'Min': '最小值',
  'Max': '最大值',
  'Range': '活动范围',
  'Coverage': '覆盖率',
  'Download your results': '下载分析结果',
  'We couldn’t finish this analysis.': '本次分析未能完成。',
  'View analysis log ↗': '查看分析日志 ↗',
  'Try again': '重试',
  'SIMPLE STEPS. MEANINGFUL DETAIL.': '简单几步，了解动作细节',
  'From movement to understanding.': '如何分析动作',
  'Record naturally': '自然地录制动作',
  'Place your camera somewhere steady, use good lighting, and keep the joints you want to analyze in view.': '将相机放稳，保证光线充足，确保要分析的关节始终在画面内。',
  'Let motion become data': '将动作转化为数据',
  'Our program detects body landmarks and calculates joint angles frame by frame. The LSTM option learns from your uploaded reference and compares the two movement sequences.': '程序会识别身体关键点，并逐帧计算关节角度。选择 LSTM 分析时，模型会从上传的参考视频中学习并比较两段动作序列。',
  'Explore your analysis': '查看分析结果',
  'Watch the annotated video, inspect angle timelines, and download your measurements for further research.': '观看带标注的视频，查看角度时间线，并下载测量数据以供进一步研究。',
  'Built for exploration, with care.': '关于使用范围',
  'Rehab Motion Lab is a research prototype. Video-based angles are 2D estimates affected by camera position and visibility. Results are not a diagnosis or a substitute for a qualified clinician’s assessment.': '康复动作实验室是一个研究原型。视频中的角度是二维估计值，会受到相机位置和关节可见性的影响。结果不能用于诊断，也不能替代合格临床专业人员的评估。',
  'Movement in focus. People at the center.': '关注动作，以人为本。',
  'RESEARCH PROTOTYPE': '研究原型',

  ' ({0})': '（{0}）',
  'not installed': '未安装',
  '{0} MB · Click to change': '{0} MB · 点击更换',
  'or browse files': '或浏览文件',
  'Upload both videos. A new LSTM learns from your reference and measures deviation in your movement. This includes training, so comparison may take several minutes.': '上传两段视频。新的 LSTM 模型会从参考视频中学习并测量你的动作偏差。由于需要训练模型，对比可能耗时几分钟。',
  'Track 33 body landmarks and major joint angles. Keep your whole body visible and the camera steady.': '追踪 33 个人体关键点和主要关节角度。请保持相机稳定，确保全身入镜。',
  'Track wrist angles on both sides. Film from the side for flexion and extension, with your hand and elbow visible.': '追踪双侧腕关节角度。请从侧面拍摄屈伸动作，确保手和肘部入镜。',
  'Detect body pose and measure shoulder, elbow, hip, and knee angles using YOLO.': '使用 YOLO 识别人体姿态，测量肩、肘、髋和膝关节的角度。',
  'Please choose an MP4, MOV, or AVI video.': '请选择 MP4、MOV 或 AVI 格式的视频。',
  'Choose a nonempty video up to 250 MB.': '请选择非空且不超过 250 MB 的视频。',
  'Choose a nonempty MP4, MOV, or AVI reference video up to 250 MB.': '请选择非空且不超过 250 MB 的 MP4、MOV 或 AVI 参考视频。',
  'Choose a video first.': '请先选择动作视频。',
  'Choose a reference video too.': '还请选择一段参考视频。',
  'Analysis in progress…': '正在分析…',
  'Analyze video ↗': '分析视频 ↗',
  'NEEDS ATTENTION': '分析失败',
  'Uploading · {0}%': '正在上传 · {0}%',
  'The server returned an unexpected response. Please try again.': '服务器返回了意外响应，请重试。',
  'Upload failed. Please try again.': '上传失败，请重试。',
  'Could not reach the analysis server. Check that it is running.': '无法连接分析服务器，请确认服务器正在运行。',
  'UPLOADING': '正在上传',
  'Uploading your video files…': '正在上传视频文件…',
  'Preparing the upload.': '正在准备上传。',
  'This analysis is unavailable. Please upload your video again.': '无法访问本次分析，请重新上传视频。',
  'IN QUEUE': '排队中',
  'ANALYZING': '正在分析',
  'Your video is in the queue.': '你的视频正在排队等待分析。',
  'Following your movement…': '正在追踪动作…',
  'Processing your uploaded pair. Reference extraction, model training, and comparison run in sequence.': '正在处理两段视频，依次提取参考动作、训练模型并对比动作。',
  '{0}% of frames processed. Charts and video preview are prepared next.': '已处理 {0}% 的视频帧，接下来将生成图表和视频预览。',
  'Processing your video. The first update may take a moment.': '正在处理视频，首次进度更新可能需要一点时间。',
  'ANALYSIS COMPLETE': '分析完成',
  'Reference: {0} · Preview shows both videos and the deviation timeline.': '参考视频：{0} · 预览包含两段视频和偏差时间线。',
  'frames analyzed': '已分析帧数',
  '{0}s': '{0} 秒',
  'video duration': '视频时长',
  'pose coverage': '姿态检测覆盖率',
  'of windows above the reference deviation threshold': '的时间窗口超过参考偏差阈值',
  '{0} windows compared. Mean reconstruction error: {1}. Higher deviation means less similarity to your uploaded reference, not an unsafe or incorrect movement.': '已比较 {0} 个时间窗口。平均重建误差：{1}。偏差越大，表示与上传参考动作的相似程度越低，并不代表动作不安全或不正确。',
  'Cannot connect to the analysis server. Start it and reload this page.': '无法连接分析服务器。请启动服务器并重新加载页面。',
  'Extracting movement from your reference video': '正在提取参考视频中的动作',
  'Training the LSTM on your reference and measuring deviation': '正在使用参考视频训练 LSTM 并测量偏差',
  'Preparing your side-by-side comparison video': '正在生成并排对比视频',
  'Browser preview unavailable. Download the annotated video to watch it locally.': '浏览器预览不可用。请下载带标注的视频在本地观看。',
  'Analysis could not finish. Check the analysis log; the video may be unreadable or a model dependency may be missing.': '分析未能完成。请检查分析日志，视频可能无法读取，或模型缺少必要的依赖。',
  'No video frames could be decoded. Try exporting the video as an H.264 MP4.': '无法解码视频帧。请尝试将视频导出为 H.264 编码的 MP4 文件。',
  'Could not analyze the reference video. Check the log and upload a readable video with the whole body visible.': '无法分析参考视频。请检查日志，并上传可读取且全身入镜的视频。',
  'LSTM comparison requires at least 214 reference frames and 64 movement frames. At 30 fps, use at least 8 seconds for the reference and 3 seconds for your movement.': 'LSTM 对比至少需要 214 帧参考画面和 64 帧动作画面。若帧率为 30 帧/秒，参考视频请至少录制 8 秒，动作视频请至少录制 3 秒。',
  'LSTM comparison failed. Both clips need at least three common joint angles visible in 60% of frames. See the analysis log for details.': 'LSTM 对比失败。两段视频都需要至少有三个相同关节的角度在 60% 的帧中可见。详情请查看分析日志。',
  'Analysis exceeded the one-hour limit. Try a shorter clip.': '分析超过了一小时的时限，请尝试上传更短的视频。',
  'Choose a supported analysis mode.': '请选择支持的分析方式。',
  'This analysis environment is not installed. See the README setup instructions.': '尚未安装此分析环境。请参阅 README 中的安装说明。',
  'Choose an MP4, MOV, or AVI reference video.': '请选择 MP4、MOV 或 AVI 格式的参考视频。',
  'Choose an MP4, MOV, or AVI movement video.': '请选择 MP4、MOV 或 AVI 格式的动作视频。',
  'The analysis queue is full. Please try again after a job finishes.': '分析队列已满，请在有任务完成后重试。',
  'The reference video must be nonempty and no larger than 250 MB.': '参考视频不能为空，且不得超过 250 MB。',
  'The input video must be nonempty and no larger than 250 MB.': '动作视频不能为空，且不得超过 250 MB。',
  'Upload is too large. Each video must be at most 250 MB (500 MB combined).': '上传文件过大。每段视频不得超过 250 MB，两段合计不得超过 500 MB。',
  'The server restarted. Please upload your video again.': '服务器已重启，请重新上传视频。',
  'left': '左侧',
  'right': '右侧',
  'left shoulder': '左肩',
  'right shoulder': '右肩',
  'left elbow': '左肘',
  'right elbow': '右肘',
  'left hip': '左髋',
  'right hip': '右髋',
  'left knee': '左膝',
  'right knee': '右膝',
  'left ankle': '左踝',
  'right ankle': '右踝'
}));

let language = 'en';
try {
  if (localStorage.getItem('rehabLanguage') === 'zh-CN') language = 'zh-CN';
} catch {
  // The switch still works when browser storage is unavailable.
}

function translate(message, ...values) {
  const text = language === 'zh-CN' ? chinese.get(message) ?? message : message;
  return text.replace(/\{(\d+)\}/g, (match, index) => values[index] ?? match);
}

const staticTranslations = [];
const textWalker = document.createTreeWalker(document.documentElement, NodeFilter.SHOW_TEXT);
for (let node = textWalker.nextNode(); node; node = textWalker.nextNode()) {
  const original = node.textContent;
  const message = original.trim();
  if (!chinese.has(message) || node.parentElement.closest('option, [data-dynamic]')) continue;
  staticTranslations.push(() => {
    node.textContent = original.replace(message, () => translate(message));
  });
}
for (const element of document.querySelectorAll('[aria-label], [alt], meta[name="description"]')) {
  for (const attribute of ['aria-label', 'alt', 'content']) {
    const message = element.getAttribute(attribute);
    if (chinese.has(message)) {
      staticTranslations.push(() => element.setAttribute(attribute, translate(message)));
    }
  }
}

const languageToggle = document.getElementById('language-toggle');
function renderLanguage() {
  document.documentElement.lang = language;
  languageToggle.querySelector('[lang="en"]').classList.toggle('current-language', language === 'en');
  languageToggle.querySelector('[lang="zh-CN"]').classList.toggle('current-language', language === 'zh-CN');
  languageToggle.setAttribute('aria-pressed', String(language === 'zh-CN'));
  staticTranslations.forEach(render => render());
}
