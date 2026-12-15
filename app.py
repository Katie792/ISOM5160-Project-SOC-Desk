"""SOC review for single alerts and small CSV files. Start with streamlit run app.py."""
import csv
import html
from pathlib import Path
import json
import io
import re

import streamlit as st
from asset_review import POLICY
from demo_local import analyze, clean, models, version, EXAMPLE, THRESHOLD

st.set_page_config(page_title="SOC Desk | Incident review", layout="wide", page_icon="🔷")
# The model chooses labels. These short prompts are written for human review.
AREAS = {
    "identity": ("Identity", "Check which account or session was involved. Confirm whether access is still needed."),
    "endpoint": ("Endpoint", "Check the affected host for signs of compromise before considering containment or recovery."),
    "network": ("Network", "Check whether the observed traffic calls for a targeted restriction. Review service impact first."),
    "config_access": ("Configuration and access", "Compare current permissions and settings with the approved ones. Flag any changes that need review."),
}
SAMPLES = {
    "Account access": EXAMPLE,
    "File sharing": "An employee accidentally made an internal customer report public on a file server.",
    "Device misuse": "A staff member used a company laptop to copy customer records for personal use.",
}
LIMIT = 50
KEYS = ["endpoint", "identity", "network", "config_access"]
# Only fixed interface text and escaped labels go into our HTML.
def ui(content):
    st.markdown(content, unsafe_allow_html=True)

ui("""<style>
:root{--ink:#122e44;--teal:#006d65;--muted:#51697c;--line:#d9e4e9}
.stApp,[data-testid="stHeader"]{background:#f2f6f9;color:var(--ink)}
[data-testid="stHeader"]{height:2.5rem;background:transparent}[data-testid=stDecoration]{display:none}.st-key-nav{margin:12px 0 4px}.st-key-samples{margin-top:12px}.section{margin:0 0 8px}.result{margin:3px 0 16px}.option{margin:8px 0 4px}.option .sub{margin-bottom:6px}[data-testid=stCaptionContainer] small{color:#536d7c!important}
[data-testid="stMainBlockContainer"]{max-width:1260px;padding:2.85rem 2.2rem 3rem}
[data-testid="stVerticalBlock"]{gap:.9rem!important}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > :is(.st-key-inputbox,.st-key-outputbox,.st-key-batchbox)),:is(.st-key-inputbox,.st-key-outputbox,.st-key-batchbox){background:white;border-color:var(--line)!important;border-radius:16px!important;padding:1.35rem!important;border:1px solid #d9e4e9!important}
[data-testid="stVerticalBlockBorderWrapper"]:has(>[data-testid="stVerticalBlock"]){box-shadow:0 3px 8px #122e4403}
.brand,.line,.result,.bar,.item{display:flex;align-items:center;justify-content:space-between;gap:12px}
.brand{padding:0 0 15px;border-bottom:1px solid #d3e1e8}
.brand strong{font-size:20px;letter-spacing:-.6px}
.leftlogo{display:flex;align-items:center;gap:11px}
.sub,.hint,.meta,[data-testid=stCaptionContainer] p{font-size:13px;color:var(--muted)!important;line-height:1.5}
.sub{font-size:14px}.meta{font-size:12px;font-weight:650;letter-spacing:.7px;text-transform:uppercase}
.heading{font-size:33px;line-height:1.25;font-weight:730;letter-spacing:-1.2px;margin:12px 0 4px}
.section{font-size:19px;letter-spacing:-.45px;font-weight:680}
.num{display:inline-block;color:var(--teal);font-size:13px;margin-right:10px;letter-spacing:1px}
.badge{color:#08695f;background:#e1f3ef;font-size:12px;white-space:nowrap;font-weight:600;border-radius:6px;padding:5px 9px}
.tile{background:#f1f6f9;border-radius:11px;padding:14px 17px;flex:1;min-width:0}
.tile b{font-size:22px;line-height:1.5;letter-spacing:-.4px;display:block}
.line b{font-size:16px}.score{font-size:15px;font-weight:650;color:#006e63;font-variant-numeric:tabular-nums}
.meter{height:5px;border-radius:5px;margin:8px 0;background:#dbe7eb;overflow:hidden}
.meter i{display:block;background:#05897c;height:100%;border-radius:5px}
.option{border-top:1px solid #e1e9ef;padding:12px 0 3px}.option .sub{margin-top:5px;color:#395164}
.stButton button,.stDownloadButton button{font-weight:600;border-radius:9px;border:1px solid #cddbe0;background:#fff;color:#143950;min-height:41px}
.stButton button[kind=primary],.stDownloadButton button[kind=primary]{background:#006d65!important;color:white!important;border-color:#006d65}
.stButton button:hover,.stDownloadButton button:hover{border-color:#006d65;color:#006d65;background:#e9f7f4}
.stButton button[kind=primary]:hover{background:#005750!important}
[data-baseweb=textarea] textarea,[data-baseweb=textarea]{background:#f8fafb;color:#132e46;font-size:15px}
[data-baseweb=textarea]{border:1px solid #bdcfd8!important;border-radius:10px}
[data-baseweb=textarea]:focus-within{border-color:#006d65!important}
.st-key-nav [data-testid=stBaseButton-segmented_controlActive],.st-key-nav button[aria-pressed=true]{background:#143953!important;color:white!important}
.st-key-nav button{padding:.46rem 1.2rem;color:#29465c;background:white;border-color:#ccdbe3}
[data-testid=stWidgetLabel] p, [data-testid=stExpander] summary p{color:#24475d;font-size:14px;font-weight:600}
[data-testid=stExpander]{background:white;border-radius:10px}
[data-testid=stExpander] details{border-color:#d8e3e9}
.st-key-samples button p{font-size:13px}
.foot{border-top:1px solid #d3e1e8;margin-top:5px;padding-top:13px}
@media(max-width:740px){.st-key-inputbox,.st-key-outputbox,.st-key-batchbox{padding:14px!important}.st-key-samples [data-testid=stHorizontalBlock]{gap:4px!important}.st-key-samples [data-testid=stColumn]{min-width:30%!important;flex:1 1 30%!important}.st-key-samples button{padding:.15rem!important;min-height:48px!important}[data-testid="stMainBlockContainer"]{padding:3rem .95rem 1rem}.heading{font-size:27px}.tile{padding:10px}.tile b{font-size:18px}.brand .meta{display:none}.leftlogo{gap:7px}.section{font-size:17px}.brand strong{font-size:18px}.brand .sub{font-size:12px}}
</style>""")
ui("""<div class="brand"><div class="leftlogo"><svg width="35" height="39" viewBox="0 0 36 40" aria-hidden="true"><path d="M18 1L34 7V19Q34 31 18 39Q2 31 2 19V7Z" fill="#123c55"/><path d="M18 7L28 11V19Q28 27 18 32Z" fill="#20ac98"/><path d="M10 19L16 25L26 14" fill="none" stroke="white" stroke-width="3" stroke-linecap="round"/></svg><strong>SOC Desk</strong><span class="sub">/ &nbsp; Banking security</span></div><div class="meta">ISOM5160 &nbsp; / &nbsp; Group 22 &nbsp; / &nbsp; Fall 2026</div></div>""")
ui('<div class="heading">Incident review</div><div class="sub">HSBC case study. Classify an alert and review possible responses.</div>')

@st.cache_resource(max_entries=1, show_spinner=False)
def get_models(ids):
    # Reuse the models until the three weight files change.
    return models()

def fill(text):
    st.session_state.alert = text

def header(num, label):
    ui(f'<div class="section"><span class="num">{num}</span>{label}</div>')

def option(key, scores):
    label, text = AREAS[key]
    ui(f'<div class="option"><div class="line"><b>{label}</b><span class="score">{scores[key]:.1%}</span></div><div class="sub">{text}</div></div>')

def show_report(data, ids):
    if data["truncated"]:
        st.warning("Part of the alert was cut off at 128 tokens. Shorten it and review again.")
    header("02","Incident and asset")
    cards = []
    for key, title in [("incident_type","Incident type"),("asset_type","Affected asset")]:
        item=data[key]
        label=item["label"]
        if item.get("decision") == "physical_storage":
            cards.append(f'<div class="tile"><div class="sub">{title}</div><b>Media</b>'
                         '<div class="hint">Storage rule · verify medium</div></div>')
            continue
        value=item["scores"][label]
        cards.append(f'<div class="tile"><div class="sub">{title}</div><b>{html.escape(label)}</b><div class="meter"><i style="width:{100*value:.2f}%"></i></div><span class="score">{value:.2%}</span> <span class="hint">model score</span></div>')
    ui('<div class="result">'+''.join(cards)+'</div>')
    asset=data["asset_type"]
    if asset["decision"] == "physical_storage":
        st.info("The alert names a physical storage medium. The storage rule changed "
                f"MiniLM’s Server prediction ({asset['scores']['Server']:.2%}) to Media. "
                "Confirm the affected asset before acting.")
    elif asset["decision"] == "review":
        st.warning("Storage is mentioned, but the context needs review. The model label was kept.")
    header("03","Response options")
    r=data["response"]
    ui('<div class="hint">Ranked by score, not urgency. Confirm the evidence before taking action.</div>')
    if r["below_threshold"]:
        st.warning("No response reached 50%. Refer this alert to an analyst.")
    for key in r["display"]:
        option(key,r["scores"])
    if r["more"]:
        with st.expander(f"More matches ({len(r['more'])})"):
            for key in r["more"]:
                option(key,r["scores"])
    with st.expander("All scores and model versions"):
        for key, label in [("incident_type","Event"), ("asset_type","Asset"), ("response","Response")]:
            item=data[key]
            if key=="response":
                path=Path(__file__).resolve().parent/"selection.json"
                chosen=json.loads(path.read_text()) if path.exists() else {"seed":7,"epoch":3}
                desc=f"MiniLM, seed {chosen['seed']}, epoch {chosen['epoch']}"
            else:
                desc=f"{item['model']}, epoch {item['epoch']}" 
            st.markdown(f"**{label}** · {desc}")
            st.write(" · ".join(f"{AREAS[k][0] if k in AREAS else k} {v:.2%}" for k,v in item["scores"].items()))
        st.caption(f"Asset rule {POLICY} · Original MiniLM label: {asset['raw_label']}. Scores above are unchanged.")
        st.caption("Response threshold 50%. Scores are uncalibrated. Each prompt is fixed text for its category.")
        st.code(f"P1 event  {ids[0]}\nP1 asset  {ids[1]}\nP2        {ids[2]}",language=None)

def single(ids):
    # A single description feeds both independent branches.
    left,right=st.columns([.95,1.1],gap="medium")
    with left,st.container(border=False,key="inputbox"):
        header("01","Incident description")
        ui('<div class="sub">Enter a short English summary. Remove names, account numbers and credentials.</div>')
        st.session_state.setdefault("alert",EXAMPLE)
        with st.container(key="samples"):
            cols=st.columns(3,gap="small")
            for col,(label,sample) in zip(cols,SAMPLES.items()):
                col.button(label,on_click=fill,args=(sample,),use_container_width=True)
        text=st.text_area("English incident description",key="alert",height=176,max_chars=2000,
                          label_visibility="collapsed",placeholder="Enter an anonymized incident here…")
        a,b=st.columns([2.4,1])
        clicked=a.button("Analyze incident",type="primary",use_container_width=True)
        b.button("Clear",on_click=fill,args=("",),use_container_width=True)
        st.caption("MiniLM classifies the asset. An explicit storage rule may change Server to Media. Review ambiguous cases manually.")
        # Remove stale predictions after the text or weights change.
        key=(text,ids,POLICY)
        if st.session_state.get("case_key")!=key or clicked:
            st.session_state.pop("report",None)
        if clicked:
            try:
                cleaned=clean(text)
                with st.spinner("Checking the incident and response options…"):
                    st.session_state.report=analyze(cleaned,get_models(ids))
                    st.session_state.case_key=key
            except ValueError as exc:
                st.warning(str(exc))
            except Exception:
                st.error("Analysis failed. Check the saved weights and access to the base models.")
    with right,st.container(border=False,key="outputbox"):
        if "report" in st.session_state:
            show_report(st.session_state.report,ids)
        else:
            header("02","Incident and asset")
            ui('<div class="result"><div class="tile"><div class="sub">Incident type</div><b>—</b><div class="hint">Error, Hacking or Misuse</div></div><div class="tile"><div class="sub">Affected asset</div><b>—</b><div class="hint">Server, Media or User Device</div></div></div>')
            header("03","Response options")
            ui('<div class="sub">Select <b>Analyze incident</b> to rank possible responses. Up to two matches appear first. You can expand the rest.</div>')
            for label,explain in [("Identity","Accounts and sessions"),("Endpoint","Devices and workloads"),("Network","Traffic restrictions"),("Configuration and access","Permissions and settings")]:
                ui(f'<div class="line option"><b>{label}</b><span class="hint">{explain}</span></div>')

def parse_csv(raw):
    # Validate the whole file before running the first model.
    if len(raw)>1048576:
        raise ValueError("Use a UTF-8 CSV file up to 1 MB.")
    try:
        stream=io.StringIO(raw.decode("utf-8-sig"),newline="")
        reader=csv.DictReader(stream,strict=True)
        if reader.fieldnames not in (["case_id","description"],["description","case_id"]):
            raise ValueError("Use exactly two columns named case_id and description.")
        records=[]
        seen=set()
        for i,row in enumerate(reader,1):
            name=(row["case_id"] or "").strip()
            if None in row or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,39}",name) or name in seen:
                raise ValueError(f"Record {i} needs a unique ID like T01 and exactly two fields.")
            seen.add(name)
            try:
                desc=clean(row["description"])
            except ValueError as exc:
                raise ValueError(f"Record {i} — {exc}") from exc
            records.append((name,desc))
            if len(records)>LIMIT:
                raise ValueError(f"Use at most {LIMIT} alerts per file.")
    except (UnicodeError,csv.Error) as exc:
        raise ValueError("Save the template as UTF-8 CSV and check the quotation marks.") from exc
    if not records:
        raise ValueError("The file has no alerts.")
    return records

def csv_data(rows):
    buf=io.StringIO(newline="")
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8-sig")

def result_row(name,data,ids):
    # IDs are checked on import. Omit the incident text from downloads.
    out={"case_id":name}
    for task in ("incident_type","asset_type"):
        item=data[task]
        out[task]=item["label"]
        out[task+"_score"]=round(item["scores"][item["label"]],7)
    asset=data["asset_type"]
    out["asset_type_raw"]=asset["raw_label"]
    out["asset_type_raw_score"]=round(asset["scores"][asset["raw_label"]],7)
    out["asset_decision"]=asset["decision"]
    out["asset_policy"]=asset["policy"]
    # There is no probability for a rule decision. Keep the model scores separately.
    if asset["decision"]=="physical_storage":
        out["asset_type_score"]=""
    for name,value in asset["scores"].items():
        out["asset_model_"+name.lower().replace(" ","_")+"_score"]=round(value,7)
    r=data["response"]
    out["top1_raw"]=max(r["scores"],key=r["scores"].get)
    out["shown"]="|".join(r["display"])
    out["additional"]="|".join(r["more"])
    out["responses"]="|".join(r["display"]+r["more"])
    for k in KEYS:
        out[k+"_score"]=round(r["scores"][k],7)
    out["truncated"]="|".join(data["truncated"])
    out["below_threshold"]=r["below_threshold"]
    out.update(dict(zip(["event_id","asset_id","response_id"],ids)))
    return out

def batch(ids):
    with st.container(border=False,key="batchbox"):
        header("01","Review a CSV file")
        st.write("Use up to 50 anonymized English alerts. Include only case_id and description. Use unique IDs such as T01.")
        st.caption("UTF-8 CSV · 1 MB or less · Up to 2,000 characters per row. Do not upload real customer data.")
        example=csv_data([dict(case_id=f"D{i:02}",description=x) for i,x in enumerate(SAMPLES.values(),1)])
        st.download_button("Download sample CSV",example,"sample_alerts.csv","text/csv")
        upload=st.file_uploader("Choose a CSV file",type=["csv"])
        if upload is None:
            st.session_state.pop("batch_result",None)
            return
        try:
            rows=parse_csv(upload.getvalue())
        except ValueError as exc:
            st.session_state.pop("batch_result",None)
            st.warning(str(exc))
            return
        key=(rows,ids,POLICY)
        if st.session_state.get("batch_key")!=key:
            st.session_state.pop("batch_result",None)
        if st.button(f"Analyze {len(rows)} alerts",type="primary"):
            st.session_state.pop("batch_result",None)
            progress=st.progress(0,text="Loading the models…")
            results=[]
            try:
                pipes=get_models(ids)
                for i,(name,desc) in enumerate(rows,1):
                    results.append(result_row(name,analyze(desc,pipes),ids))
                    progress.progress(i/len(rows),text=f"Reviewed {i} of {len(rows)} alerts")
                st.session_state.batch_result=results
                st.session_state.batch_key=key
            except Exception:
                st.error("Could not finish this batch. Check the model files. No partial results were exported.")
            finally:
                progress.empty()
        if "batch_result" not in st.session_state:
            return
        res=st.session_state.batch_result
        header("02","Batch results")
        st.caption(f"{len(res)} reviewed · {sum(bool(x['truncated']) for x in res)} truncated · {sum(x['below_threshold'] for x in res)} with no match at 50% or higher")
        reason={"physical_storage":"Storage rule", "model":"Model", "review":"Check context"}
        grid=[{"Case":x["case_id"],"Incident":x["incident_type"],"Asset":x["asset_type"],
               "Asset decision":reason[x["asset_decision"]],
               "Response options":", ".join(AREAS[k][0] for k in x["shown"].split("|") if k) or "Manual review",
               "More matches":", ".join(AREAS[k][0] for k in x["additional"].split("|") if k) or "—",
               "Input":"Truncated" if x["truncated"] else "Full"} for x in res]
        st.dataframe(grid,hide_index=True,use_container_width=True)
        st.caption(f"Asset rule {POLICY} · Storage rule changed Server to Media in "
                   f"{sum(x['asset_decision']=='physical_storage' for x in res)} cases. "
                   "The CSV keeps the original model label and scores. Rule decisions have no confidence score.")
        st.download_button("Export results CSV",csv_data(res),"soc_results.csv","text/csv",type="primary")
        st.caption("Response options shows up to two matches at 50% or higher. The file includes all scores and matches. The raw top label can be below the cutoff. Alert text is omitted.")
        with st.expander("Model versions"):
            st.code("Event / asset / response\n"+"  ".join(ids),language=None)

def main():
    mode=st.segmented_control("Review mode",["Single alert","Batch CSV"],default="Single alert",key="nav",label_visibility="collapsed")
    try:
        ids=version()
    except Exception:
        st.error("The model files or validation logs are missing or inconsistent. Check local_results and p2.")
        return
    if mode=="Batch CSV":
        batch(ids)
    else:
        single(ids)
    ui('<div class="foot line"><span class="hint">Scores are uncalibrated. Review every suggestion. No action is taken automatically.</span><span class="badge">Analyst review</span></div>')
    st.caption("Independent student project for an HSBC use case. No affiliation with HSBC.")

if __name__=="__main__":
    main()
