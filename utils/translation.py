from googletrans import Translator
import asyncio
import inspect


def _run_awaitable_safely(awaitable):
    """Run an awaitable in a dedicated event loop to avoid interfering
    with any running loop in the environment (prevents 'Event loop is closed' on shutdown).
    """
    try:
        # If there's no running loop, asyncio.run is safe
        if not asyncio.get_event_loop().is_running():
            return asyncio.run(awaitable)
    except RuntimeError:
        # get_event_loop() can raise if there is no loop set for the current thread
        return asyncio.run(awaitable)

    # If a loop is running in this thread, create a new loop in a separate thread
    # to execute the awaitable and block until done.
    import threading

    result_container = {}

    def _target():
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            result_container['result'] = loop.run_until_complete(awaitable)
        finally:
            try:
                loop.close()
            except Exception:
                pass

    t = threading.Thread(target=_target)
    t.start()
    t.join()
    return result_container.get('result')


def parallel_translate(texts, target):
    """Translate a list of texts to `target` language.

    The googletrans API may expose either a synchronous or an asynchronous
    translate() implementation depending on the installed package/version.
    This function detects coroutine returns and executes them safely without
    leaving a running/closed event loop in the main thread.
    """
    translator = Translator()
    results = []
    for text in texts:
        try:
            res = translator.translate(text, dest=target)
            # If the translator returns an awaitable/coroutine, run it safely
            if inspect.isawaitable(res) or asyncio.iscoroutine(res):
                res = _run_awaitable_safely(res)
            translated = getattr(res, 'text', str(res))
        except Exception:
            translated = text
        results.append(translated)
    return results
