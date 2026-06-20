import os
import wikipedia
import requests
import datetime
import feedparser
import urllib.parse
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from typing import Annotated
from typing_extensions import TypedDict
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from dotenv import load_dotenv

load_dotenv()

# ── Wikipedia ────────────────────────────────────────────────────
@tool
def wikipedia_agent(query: str) -> str:
    """Search Wikipedia for factual knowledge about people, places, science, history."""
    try:
        result = wikipedia.summary(query, sentences=4, auto_suggest=False)
        return result
    except wikipedia.DisambiguationError as e:
        try:
            return wikipedia.summary(e.options[0], sentences=4, auto_suggest=False)
        except:
            return f"Multiple results found: {', '.join(e.options[:5])}. Please be more specific."
    except:
        return "Information not found on Wikipedia."

# ── Weather ──────────────────────────────────────────────────────
@tool
def weather_agent(city: str) -> str:
    """Get current weather and forecast for any city in the world."""
    try:
        geo = requests.get(
            f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1",
            timeout=5
        ).json()
        if "results" not in geo:
            return f"City '{city}' not found."
        r = geo["results"][0]
        lat, lon, country = r["latitude"], r["longitude"], r.get("country", "")
        weather = requests.get(
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lon}"
            f"&current_weather=true"
            f"&hourly=relativehumidity_2m,windspeed_10m"
            f"&daily=temperature_2m_max,temperature_2m_min,precipitation_sum"
            f"&timezone=auto&forecast_days=3",
            timeout=5
        ).json()
        cw = weather["current_weather"]
        temp = cw["temperature"]
        wind = cw["windspeed"]
        code = cw["weathercode"]

        weather_desc = {
            0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
            45: "Foggy", 48: "Foggy", 51: "Light drizzle", 53: "Drizzle",
            61: "Light rain", 63: "Rain", 65: "Heavy rain",
            71: "Light snow", 73: "Snow", 75: "Heavy snow",
            80: "Rain showers", 81: "Rain showers", 82: "Heavy showers",
            95: "Thunderstorm", 96: "Thunderstorm with hail"
        }.get(code, "Unknown")

        daily = weather.get("daily", {})
        max_t = daily.get("temperature_2m_max", [None, None, None])
        min_t = daily.get("temperature_2m_min", [None, None, None])
        precip = daily.get("precipitation_sum", [None, None, None])

        return (
            f"🌤 Weather in {city.title()}, {country}:\n"
            f"   Now     : {temp}°C — {weather_desc}\n"
            f"   Wind    : {wind} km/h\n"
            f"   Today   : {min_t[0]}°C – {max_t[0]}°C | Rain: {precip[0]}mm\n"
            f"   Tomorrow: {min_t[1]}°C – {max_t[1]}°C | Rain: {precip[1]}mm\n"
            f"   Day 3   : {min_t[2]}°C – {max_t[2]}°C | Rain: {precip[2]}mm"
        )
    except requests.Timeout:
        return "Weather API timed out. Please try again."
    except Exception as e:
        return f"Could not fetch weather: {str(e)}"

# ── Math ─────────────────────────────────────────────────────────
@tool
def math_agent(expression: str) -> str:
    """Solve any math expression or calculation safely."""
    try:
        # Safe eval — only math operations
        allowed = {k: v for k, v in vars(__import__('math')).items() if not k.startswith('_')}
        allowed.update({'abs': abs, 'round': round, 'pow': pow})
        result = eval(expression, {"__builtins__": {}}, allowed)
        return f"Result: {result}"
    except ZeroDivisionError:
        return "Error: Division by zero."
    except Exception:
        return f"Could not evaluate: '{expression}'. Please use standard math syntax."

# ── Time ─────────────────────────────────────────────────────────
CITY_TIMEZONES = {
    "kolkata": "Asia/Kolkata", "calcutta": "Asia/Kolkata",
    "mumbai": "Asia/Kolkata", "bombay": "Asia/Kolkata",
    "delhi": "Asia/Kolkata", "new delhi": "Asia/Kolkata",
    "bangalore": "Asia/Kolkata", "bengaluru": "Asia/Kolkata",
    "chennai": "Asia/Kolkata", "hyderabad": "Asia/Kolkata",
    "pune": "Asia/Kolkata", "ahmedabad": "Asia/Kolkata", "india": "Asia/Kolkata",
    "new york": "America/New_York", "nyc": "America/New_York",
    "boston": "America/New_York", "miami": "America/New_York",
    "chicago": "America/Chicago", "houston": "America/Chicago", "dallas": "America/Chicago",
    "denver": "America/Denver", "phoenix": "America/Phoenix",
    "los angeles": "America/Los_Angeles", "la": "America/Los_Angeles",
    "san francisco": "America/Los_Angeles", "seattle": "America/Los_Angeles",
    "las vegas": "America/Los_Angeles",
    "london": "Europe/London", "uk": "Europe/London",
    "paris": "Europe/Paris", "france": "Europe/Paris",
    "berlin": "Europe/Berlin", "germany": "Europe/Berlin",
    "madrid": "Europe/Madrid", "spain": "Europe/Madrid",
    "rome": "Europe/Rome", "italy": "Europe/Rome",
    "amsterdam": "Europe/Amsterdam", "moscow": "Europe/Moscow", "russia": "Europe/Moscow",
    "istanbul": "Europe/Istanbul", "turkey": "Europe/Istanbul",
    "dubai": "Asia/Dubai", "uae": "Asia/Dubai",
    "riyadh": "Asia/Riyadh", "saudi arabia": "Asia/Riyadh",
    "doha": "Asia/Qatar", "kuwait": "Asia/Kuwait",
    "tehran": "Asia/Tehran", "israel": "Asia/Jerusalem",
    "tokyo": "Asia/Tokyo", "japan": "Asia/Tokyo",
    "beijing": "Asia/Shanghai", "shanghai": "Asia/Shanghai", "china": "Asia/Shanghai",
    "hong kong": "Asia/Hong_Kong", "singapore": "Asia/Singapore",
    "seoul": "Asia/Seoul", "south korea": "Asia/Seoul",
    "bangkok": "Asia/Bangkok", "thailand": "Asia/Bangkok",
    "jakarta": "Asia/Jakarta", "indonesia": "Asia/Jakarta",
    "karachi": "Asia/Karachi", "pakistan": "Asia/Karachi",
    "dhaka": "Asia/Dhaka", "bangladesh": "Asia/Dhaka",
    "kathmandu": "Asia/Kathmandu", "nepal": "Asia/Kathmandu",
    "colombo": "Asia/Colombo", "sri lanka": "Asia/Colombo",
    "yangon": "Asia/Rangoon", "myanmar": "Asia/Rangoon",
    "sydney": "Australia/Sydney", "melbourne": "Australia/Melbourne",
    "australia": "Australia/Sydney", "brisbane": "Australia/Brisbane",
    "auckland": "Pacific/Auckland", "new zealand": "Pacific/Auckland",
    "cairo": "Africa/Cairo", "egypt": "Africa/Cairo",
    "lagos": "Africa/Lagos", "nigeria": "Africa/Lagos",
    "nairobi": "Africa/Nairobi", "kenya": "Africa/Nairobi",
    "johannesburg": "Africa/Johannesburg", "south africa": "Africa/Johannesburg",
    "toronto": "America/Toronto", "canada": "America/Toronto",
    "vancouver": "America/Vancouver",
    "mexico city": "America/Mexico_City", "mexico": "America/Mexico_City",
    "sao paulo": "America/Sao_Paulo", "brazil": "America/Sao_Paulo",
    "buenos aires": "America/Argentina/Buenos_Aires",
}

@tool
def time_agent(city: str) -> str:
    """Get the current date and time for any city or country in the world."""
    key = city.strip().lower()
    tz_name = CITY_TIMEZONES.get(key)
    if not tz_name:
        for city_key, tz in CITY_TIMEZONES.items():
            if city_key in key:
                tz_name = tz
                break
    if not tz_name:
        try:
            ZoneInfo(city)
            tz_name = city
        except (ZoneInfoNotFoundError, KeyError):
            pass
    if tz_name:
        tz = ZoneInfo(tz_name)
        now = datetime.datetime.now(tz)
        return (
            f"🕐 Current date & time in {city.title()}:\n"
            f"   Date : {now.strftime('%A, %d %B %Y')}\n"
            f"   Time : {now.strftime('%I:%M:%S %p')} ({now.strftime('%Z, UTC%z')})"
        )
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    return (
        f"⚠️ Timezone for '{city}' not found.\n"
        f"   UTC: {now_utc.strftime('%A, %d %B %Y %I:%M:%S %p UTC')}\n"
        f"   Try a major nearby city like 'Mumbai' or 'Delhi'."
    )

# ── News ─────────────────────────────────────────────────────────
@tool
def news_agent(topic: str) -> str:
    """Fetch the latest real-world news headlines for any topic."""
    try:
        encoded = urllib.parse.quote_plus(topic)
        rss_url = f"https://news.google.com/rss/search?q={encoded}&hl=en-US&gl=US&ceid=US:en"
        feed = feedparser.parse(rss_url)
        if feed.entries:
            lines = [f"📰 Latest news for '{topic}':\n"]
            for i, entry in enumerate(feed.entries[:5], 1):
                title = entry.get("title", "No title")
                headline, source = (title.rsplit(" - ", 1) if " - " in title else (title, ""))
                published = entry.get("published", "")[:22]
                link = entry.get("link", "")
                lines.append(f"{i}. {headline}")
                lines.append(f"   {source} | {published}")
                lines.append(f"   🔗 {link}\n")
            return "\n".join(lines)
        rss_error_msg = "RSS feed returned 0 entries"
    except Exception as e:
        rss_error_msg = str(e)

    # Fallback: Wikipedia
    try:
        results = wikipedia.search(topic, results=3)
        summaries = []
        for title in results:
            try:
                s = wikipedia.summary(title, sentences=2, auto_suggest=False)
                summaries.append(f"• {title}: {s}")
            except:
                continue
        if summaries:
            return f"⚠️ Live news unavailable. Wikipedia context:\n\n" + "\n\n".join(summaries)
    except:
        pass

    return f"❌ Could not fetch news for '{topic}'. Please check your connection."

# ── Coding ───────────────────────────────────────────────────────
@tool
def coding_agent(task: str) -> str:
    """
    Help with programming questions, code explanation, debugging,
    algorithms, and best practices across all languages.
    Return detailed code with explanations.
    """
    return f"CODING_TASK: {task}"

# ── Graph setup ──────────────────────────────────────────────────
tools = [wikipedia_agent, weather_agent, math_agent, time_agent, news_agent, coding_agent]

class State(TypedDict):
    messages: Annotated[list, add_messages]

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
llm_with_tools = llm.bind_tools(tools)

system_prompt = SystemMessage(content="""
You are a highly capable AI assistant with specialized tools. Be concise, accurate, and helpful.

Route to tools like this:
- wikipedia_agent → facts, people, history, science, definitions
- weather_agent → weather, temperature, forecast, climate
- math_agent → any calculation, arithmetic, algebra, geometry
- time_agent → current time, date, timezone queries
- news_agent → latest news, recent events, headlines
- coding_agent → code, programming, debugging, algorithms

For coding questions, always provide complete working code with clear explanations.
For general conversation, respond naturally without using tools.
Keep responses clear and well-formatted.
""")

def chatbot(state: State):
    messages = [system_prompt] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

def should_continue(state: State):
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    return END

graph_builder = StateGraph(State)
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_node("tools", ToolNode(tools))
graph_builder.add_edge(START, "chatbot")
graph_builder.add_conditional_edges("chatbot", should_continue, {"tools": "tools", END: END})
graph_builder.add_edge("tools", "chatbot")
graph = graph_builder.compile()