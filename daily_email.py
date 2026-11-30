"""
daily email of today's actions, the same as "Today's actions" on the website (uses trading.py)
sent by .github/workflows/daily_email.yml every weekday at 22:00 uk time

needs three environment variables (github secrets): EMAIL_USER, EMAIL_APP_PASSWORD, EMAIL_TO
test locally without sending:  python daily_email.py --dry
"""
import os
import smtplib
import sys
from datetime import datetime
from email.message import EmailMessage
from zoneinfo import ZoneInfo
import pandas as pd
import trading as tr

site_url="https://market-stress-complexity-science.streamlit.app"
send_hour=22                # uk time
buy_color="#1f6f4a"
sell_color="#8a2b4f"
ink="#16181d"
muted="#6b7079"


def right_time():
    # the workflow is scheduled at 21:xx and 22:xx utc; london is utc+1 in summer and utc+0 in winter,
    # so the 21 utc run is the 22:00 one in summer and the 22 utc run in winter.
    # this goes by the scheduled hour, not the clock, so a late start by github does not skip the email
    if os.environ.get("FORCE_SEND")=="1":
        return True
    schedule=os.environ.get("SCHEDULE","")
    utc_hour=int(schedule.split()[1]) if len(schedule.split())>1 else datetime.now(ZoneInfo("UTC")).hour
    offset=int(datetime.now(ZoneInfo("Europe/London")).utcoffset().total_seconds()//3600)
    ny_today=pd.Timestamp(datetime.now(ZoneInfo("America/New_York")).date())
    return (utc_hour+offset)%24==send_hour and tr.us_day.is_on_offset(ny_today)


def word(old,new):
    if new>old:
        return "BUY FULL" if new-old>0.9 else "BUY HALF"
    return "SELL ALL" if new==0 else "SELL HALF"


def held_word(x):
    return {0:"nothing",0.5:"half",1:"full"}.get(x,f"{x:.0%}")


def collect():
    res={}
    failed=[]
    for t in tr.stocks:
        try:
            res[t]=tr.replay(t,tr.load_prices(t))
        except Exception as err:
            failed.append(f"{t} ({err})")
    return res,failed


def build(res,failed):
    us=[t for t in res if tr.exchange(t)[0]=="America/New_York"] or list(res)
    late=[t for t in res if res[t]["last_date"]<tr.expected_last_close(t)]
    fresh=[t for t in us if t not in late] or us
    based=max(res[t]["last_date"] for t in fresh)
    act_on=tr.next_trading_day(based,fresh[0])
    todo=[t for t in res if res[t]["action"] is not None and t not in late]
    buys=sum(1 for t in todo if res[t]["action"][1]>res[t]["action"][0])
    sells=len(todo)-buys

    subject=(f"Stock actions for {act_on:%a %d %b}: {buys} buy, {sells} sell" if todo
        else f"Stock actions for {act_on:%a %d %b}: no actions")
    if late:
        subject+=f" (late data: {', '.join(late)})"

    # plain text
    lines=[f"Based on the US close of {based:%a %d %b %Y}. Act on {act_on:%a %d %b %Y}, at the open.",""]
    if late:
        lines+=[f"LATE DATA, do not trade these: {', '.join(late)} (last close {min(res[t]['last_date'] for t in late):%d %b})",""]
    if todo:
        lines+=["Actions:"]+[f"  {t}: {word(*res[t]['action'])} ({res[t]['reason']})" for t in todo]
    else:
        lines+=["No actions."]
    lines+=["","All stocks:"]
    for t,r in res.items():
        now=word(*r["action"]) if r["action"] is not None else "no change"
        lines.append(f"  {t}: held {held_word(r['held'])}, trend {r['trend']}, close {r['close']:,.2f} ({r['last_date']:%d %b}), today {now}")
    if failed:
        lines+=["",f"Could not load: {', '.join(failed)}"]
    lines+=["",site_url]
    text="\n".join(lines)

    # html
    def pill(label,bg,fg,border="none"):
        return (f'<span style="display:inline-block;padding:3px 10px;border-radius:999px;background:{bg};color:{fg};border:{border};'
            f'font-size:12px;font-weight:600;letter-spacing:0.05em">{label}</span>')

    def action_pill(r):
        if r["action"] is None:
            if r["held"]==0:
                return pill("STAY OUT","#ebe8e1","#3d424b")
            return pill(f"HOLD {held_word(r['held']).upper()}","#ffffff",ink,f"1px solid {ink}")
        old,new=r["action"]
        return pill(("▲ " if new>old else "▼ ")+word(old,new),buy_color if new>old else sell_color,"#ffffff")

    cell="padding:8px 10px;border-bottom:1px solid #e6e3dc;font-size:14px"
    head=f"padding:6px 10px;border-bottom:1px solid #d8d4ca;font-size:11px;color:{muted};text-transform:uppercase;letter-spacing:0.06em;text-align:left"
    html=[f'<div style="font-family:Helvetica,Arial,sans-serif;color:{ink};max-width:680px">',
        f'<h2 style="margin:0 0 12px">Today\'s actions</h2>',
        f'<table style="border-collapse:separate;border-spacing:8px 0;margin:0 -8px 14px"><tr>'
        f'<td style="padding:10px 14px;border:1px solid #d8d4ca;border-radius:8px"><div style="font-size:11px;color:{muted};text-transform:uppercase">based on the US close of</div>'
        f'<div style="font-size:18px">{based:%a %d %b %Y}</div></td>'
        f'<td style="padding:10px 14px;background:#16181d;border-radius:8px"><div style="font-size:11px;color:#c9c5bb;text-transform:uppercase">act on</div>'
        f'<div style="font-size:18px;color:#ffffff">{act_on:%a %d %b %Y}, at the open</div></td></tr></table>']
    if late:
        html.append(f'<div style="padding:10px 14px;background:#fdf3d8;border-radius:8px;color:#5a3708;font-size:14px;margin-bottom:14px">'
            f'No new close since {min(res[t]["last_date"] for t in late):%a %d %b %Y} for {", ".join(late)}. Do not trade on this list for these stocks.</div>')
    if todo:
        html.append(f'<table style="border-collapse:collapse;width:100%;margin-bottom:18px"><tr><th style="{head}">stock</th><th style="{head}">action</th><th style="{head}">why</th></tr>')
        for t in todo:
            html.append(f'<tr><td style="{cell};font-weight:600">{t}</td><td style="{cell}">{action_pill(res[t])}</td><td style="{cell}">{res[t]["reason"]}</td></tr>')
        html.append("</table>")
    else:
        html.append('<p style="font-size:15px;margin:0 0 18px">No actions today: hold what you have.</p>')
    html.append(f'<h3 style="margin:0 0 6px;font-size:15px">All stocks</h3>'
        f'<table style="border-collapse:collapse;width:100%"><tr><th style="{head}">stock</th><th style="{head}">today</th>'
        f'<th style="{head}">held</th><th style="{head}">trend</th><th style="{head}">close</th></tr>')
    for t,r in res.items():
        flag=" ⚠" if t in late else ""
        html.append(f'<tr><td style="{cell};font-weight:600">{t}{flag}</td><td style="{cell}">{action_pill(r)}</td>'
            f'<td style="{cell}">{held_word(r["held"])}</td><td style="{cell}">{r["trend"]}</td>'
            f'<td style="{cell}">{r["close"]:,.2f} <span style="color:{muted}">({r["last_date"]:%d %b})</span></td></tr>')
    html.append("</table>")
    if failed:
        html.append(f'<p style="color:{muted};font-size:13px">Could not load: {", ".join(failed)}</p>')
    html.append(f'<p style="font-size:13px;margin-top:18px"><a href="{site_url}" style="color:#2f5d8a">Open the website</a></p></div>')
    return subject,text,"".join(html)


def send(subject,text,html):
    user=os.environ["EMAIL_USER"]
    msg=EmailMessage()
    msg["Subject"]=subject
    msg["From"]=user
    msg["To"]=os.environ["EMAIL_TO"]
    msg.set_content(text)
    msg.add_alternative(html,subtype="html")
    with smtplib.SMTP_SSL("smtp.gmail.com",465,timeout=30) as server:
        server.login(user,os.environ["EMAIL_APP_PASSWORD"])
        server.send_message(msg)


if __name__=="__main__":
    dry="--dry" in sys.argv
    if not dry and not right_time():
        print("not the 22:00 uk run, or not a us trading day: nothing sent")
        sys.exit(0)
    res,failed=collect()
    if not res:
        subject,text,html="Stock actions: could not load any prices","Could not load: "+", ".join(failed),"Could not load: "+", ".join(failed)
    else:
        subject,text,html=build(res,failed)
    if dry:
        print(subject)
        print()
        print(text)
    else:
        send(subject,text,html)
        print("sent:",subject)
