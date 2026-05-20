import json

INPUT_FILE = "kitchen_assistant.jsonl"

def main():
    unique_actions = set()
    unique_arguments = set()
    unique_aps = set()

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)

            for prop_info in entry.get("prop_dict", {}).values():
                # --- canonical action ---
                action = prop_info.get("action_canon")
                if action:
                    unique_actions.add(action)

                # --- canonical arguments ---
                args = prop_info.get("args_canon", []) or []
                for arg in args:
                    if arg:
                        unique_arguments.add(arg)

                # --- canonical AP: action(args...) ---
                if action:
                    if args:
                        ap = f"{action}(" + ",".join(args) + ")"
                    else:
                        ap = action
                    unique_aps.add(ap)

    print(f"Unique canonical actions:   {len(unique_actions)}")
    print(f"Unique canonical arguments: {len(unique_arguments)}")
    print(f"Unique atomic propositions: {len(unique_aps)}")

    # Optional: show a few samples
    print("\nSample APs:")
    for ap in list(unique_aps)[:20]:
        print("  ", ap)

if __name__ == "__main__":
    main()
