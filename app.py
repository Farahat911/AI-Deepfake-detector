import gradio as gr

# project settings
PROJECT_NAME = "Deepfake detector"
TEAM_MEMBERS = ["الاسم الأول", "الاسم الثاني", "الاسم الثالث", "الاسم الرابع"]
GITHUB_URL = "https://github.com/your-username/your-repo"

# prediction functions (placeholders until models are connected)
def predict_image(file):
    if file is None:
        return "ارفعي صورة الأول"
    return "لسه مفيش موديل للصور"

def predict_video(file):
    if file is None:
        return "ارفعي فيديو الأول"
    return "لسه مفيش موديل للفيديو"

def predict_audio(file):
    if file is None:
        return "ارفعي ملف صوتي الأول"
    return "لسه مفيش موديل للصوت"

CSS = """
body, gradio-app { background: #070d24 !important; }
.gradio-container {
  background: radial-gradient(circle at 50% 0%, #1f2f6b 0%, #0b1433 45%, #070d24 100%) !important;
  direction: rtl; font-family: 'Segoe UI', Tahoma, Arial, sans-serif !important;
  max-width: 1250px !important; margin: auto !important; color: #e8eeff;
}
#cards { direction: rtl; }
main, main.fillable, .app { max-width: 1250px !important; width: 100% !important; }
.gradio-container, .gradio-container > .main, .gradio-container .contain, .gradio-container .fillable { max-width: 1250px !important; width: 100% !important; }
footer { display: none !important; }
.hero { text-align: center; padding: 28px 10px 8px; }
.badge { display: inline-block; padding: 6px 18px; border-radius: 999px;
  background: rgba(34,211,238,.12); border: 1px solid #22d3ee; color: #7fe7f5; font-size: 14px; }
.hero h1 { font-size: 52px; margin: 18px 0 6px; color: #fff; font-weight: 800; }
.hero p { color: #b9c6ee; font-size: 17px; line-height: 1.9; max-width: 720px; margin: 8px auto; }
.real { color: #34d399; font-weight: 700; } .fake { color: #f472b6; font-weight: 700; }
.card { background: linear-gradient(160deg, rgba(30,48,100,.75), rgba(14,24,60,.85)) !important;
  border: 1px solid rgba(120,160,255,.25) !important; border-radius: 22px !important;
  padding: 18px !important; box-shadow: 0 10px 40px rgba(0,0,0,.4); }
.card.mid { border-color: #22d3ee !important; box-shadow: 0 0 30px rgba(34,211,238,.3); }
.card-title { display:flex; justify-content:space-between; align-items:center; direction: rtl; }
.card-title h3 { margin:0; color:#fff; font-size:22px; }
.card-title small { color:#9fb0e0; display:block; direction:ltr; text-align:right; }
.tag { background: rgba(255,255,255,.12); padding: 3px 12px; border-radius: 8px; color:#cdd8ff; font-size:13px; }
.card .block, .card .form { background: transparent !important; border: none !important; }
.card [data-testid="file-upload"], .card .upload-container, .card .file-preview-holder, .card .wrap {
  background: rgba(20,36,82,.6) !important; color: #cfe0ff !important; }
.card .upload-container, .card button.center, .card .border {
  border: 2px dashed #5aa9ff !important; border-radius: 16px !important; }
.card textarea, .card input[type=text] { background: rgba(10,18,45,.8) !important; color: #fff !important;
  border: 1px solid rgba(120,160,255,.3) !important; border-radius: 12px !important; text-align: right; direction: rtl; }
.card label span, .card .label-wrap span { color: #9fb0e0 !important; }
.footer { text-align:center; margin: 30px 0 18px; padding: 20px; border-top: 1px solid rgba(120,160,255,.2); }
.footer-title { color:#9fb0e0; margin-bottom:10px; font-size:15px; }
.members { display:flex; gap:10px; justify-content:center; flex-wrap:wrap; margin-bottom:14px; }
.member { background: rgba(255,255,255,.08); padding:6px 16px; border-radius:999px; color:#e8eeff; }
.gh { color:#7fe7f5 !important; text-decoration:none; font-weight:700; direction:ltr; display:inline-block; }
.scan-btn { background: linear-gradient(90deg, #3b6fd8, #5a8cf0) !important; color: #fff !important;
  border: none !important; border-radius: 12px !important; font-size: 17px !important; font-weight: 700 !important; }
.scan-btn:hover { filter: brightness(1.15); }
"""
def card_head(title, sub, tag):
    return f"""<div class="card-title"><span class="tag">{tag}</span>
    <div><h3>{title}</h3><small>{sub}</small></div></div>"""

with gr.Blocks(css=CSS, title=PROJECT_NAME, fill_width=True) as demo:
    gr.HTML(f"""<div class="hero">
      <span class="badge">● فحص الذكاء الاصطناعي للوسائط الرقمية</span>
      <h1>{PROJECT_NAME}</h1>
      <p>ارفعي ملفاً صوتياً أو صورة أو مقطع فيديو للتحقق فوراً مما إذا كان المحتوى
      <span class="real">حقيقياً</span> أم <span class="fake">مزوراً</span> مع عرض نسبة الدقة.</p>
    </div>""")

    with gr.Row(equal_height=False, elem_id="cards"):
        with gr.Column(elem_classes="card", min_width=260):
            gr.HTML(card_head("رفع صورة", "JPG, PNG, WEBP", "Image"))
            i_in = gr.File(label="اضغطي لاختيار صورة أو اسحبيها هنا",
                           file_types=["image"], type="filepath")
            i_btn = gr.Button("افحص الصورة", elem_classes="scan-btn")
            i_out = gr.Textbox(label="النتيجة", interactive=False, lines=2)

        with gr.Column(elem_classes=["card", "mid"], min_width=260):
            gr.HTML(card_head("رفع فيديو", "MP4, WEBM, MOV", "Video"))
            v_in = gr.File(label="اضغطي لاختيار فيديو أو اسحبيه هنا",
                           file_types=["video"], type="filepath")
            v_btn = gr.Button("افحص الفيديو", elem_classes="scan-btn")
            v_out = gr.Textbox(label="النتيجة", interactive=False, lines=2)
        with gr.Column(elem_classes="card", min_width=260):
            gr.HTML(card_head("رفع صوت", "MP3, WAV, OGG, M4A", "Audio"))
            a_in = gr.File(label="اضغطي لاختيار ملف صوتي أو اسحبيه هنا",
                           file_types=["audio"], type="filepath")
            a_btn = gr.Button("افحص الصوت", elem_classes="scan-btn")
            a_out = gr.Textbox(label="النتيجة", interactive=False, lines=2)

    members = "".join(f'<span class="member">{m}</span>' for m in TEAM_MEMBERS)
    gr.HTML(f"""<div class="footer">
      <div class="footer-title">فريق العمل</div>
      <div class="members">{members}</div>
      <a class="gh" href="{GITHUB_URL}" target="_blank">GitHub &#8599;</a>
    </div>""")

    i_btn.click(predict_image, i_in, i_out)
    v_btn.click(predict_video, v_in, v_out)
    a_btn.click(predict_audio, a_in, a_out)

if __name__ == "__main__":
    demo.launch()
