"""Entry point: reads $PORT (injected by Maritime) and starts the server."""
import os

import uvicorn

if __name__ == "__main__":
    try:  # the micro-VM's /etc/hosts can be empty
        with open("/etc/hosts", "a+") as f:
            f.seek(0)
            if "localhost" not in f.read():
                f.write("127.0.0.1 localhost\n")
    except OSError:
        pass
    uvicorn.run("agent.server:app", host="0.0.0.0", port=int(os.getenv("PORT", "8080")))
