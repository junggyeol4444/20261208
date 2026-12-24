"""`python -m autonomous_ai` 진입점.

사용법:
    python -m autonomous_ai                # 지식 시스템 데모
    python -m autonomous_ai demo           # 지식 시스템 데모
    python -m autonomous_ai jarvis         # Jarvis 대화
    python -m autonomous_ai voice          # Jarvis 음성 대화
    python -m autonomous_ai autonomy       # 자율 루프
    python -m autonomous_ai web            # 웹 수집 (web/faq)
"""
import sys


def main():
    if len(sys.argv) > 1:
        cmd = sys.argv[1]
        sys.argv = sys.argv[1:]
        if cmd == "demo":
            from .demo import main as m
            m()
            return
        if cmd == "jarvis":
            from .jarvis import main as m
            m()
            return
        if cmd == "voice":
            from .jarvis import main as m
            sys.argv.append("--voice")
            m()
            return
        if cmd == "autonomy":
            from .autonomy_cli import main as m
            m()
            return
        if cmd == "web":
            from .web_collector_cli import main as m
            m()
            return
        print(f"알 수 없는 명령: {cmd}")
        print(
            "사용법: python -m autonomous_ai "
            "[demo|jarvis|voice|autonomy|web]"
        )
        return

    from .demo import main as m
    m()


if __name__ == "__main__":
    main()