# -*- coding: utf-8 -*-
# ╔══════════════════════════════════════════════════════════════════╗
# ║   VISHV TOOL DEFINITIONS — Structured Tool Calling Schemas      ║
# ║   Used by tool_agent.py for OpenAI/Groq Tools API               ║
# ╚══════════════════════════════════════════════════════════════════╝

VISHV_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_research",
            "description": (
                "Search the web and get current information. "
                "Use for: news, facts, current events, anything that needs internet."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query"
                    },
                    "deep": {
                        "type": "boolean",
                        "description": "True for deep multi-source RAG research, False for quick search",
                        "default": False
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_code",
            "description": (
                "Execute Python or Bash code. "
                "Use for: calculations, data analysis, file processing, automation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Code to execute"
                    },
                    "language": {
                        "type": "string",
                        "enum": ["python", "bash"],
                        "default": "python"
                    }
                },
                "required": ["code"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_file",
            "description": (
                "Analyze a file — CSV, PDF, image, Excel, code file. "
                "Extracts data and insights."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Full path to the file"
                    },
                    "question": {
                        "type": "string",
                        "description": "What do you want to know about this file?"
                    }
                },
                "required": ["file_path", "question"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "memory_recall",
            "description": "Search past conversations and remembered facts about the user.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to remember about"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "vision_analyze",
            "description": "Take a screenshot and analyze it, or analyze an uploaded image.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["screenshot", "analyze_file"]
                    },
                    "file_path": {
                        "type": "string",
                        "description": "Image file path (only for analyze_file)"
                    },
                    "question": {
                        "type": "string",
                        "description": "What to analyze"
                    }
                },
                "required": ["action", "question"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "system_action",
            "description": "Control the computer — open apps, manage files, run commands.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "description": "Action to perform"
                    },
                    "target": {
                        "type": "string",
                        "description": "Target (app name, file path, URL, etc.)"
                    }
                },
                "required": ["action"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "generate_diagram",
            "description": "Generate visual diagrams — ER, UML, sequence, class, flowchart.",
            "parameters": {
                "type": "object",
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": ["er", "uml", "sequence", "class", "flowchart", "state"]
                    },
                    "description": {
                        "type": "string",
                        "description": "What the diagram should show"
                    }
                },
                "required": ["type", "description"]
            }
        }
    }
]
