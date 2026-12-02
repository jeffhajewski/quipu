// Serves the static site in ../../website. The Worker runs before the
// assets so that a request over plain HTTP, or to the www host, is sent
// to https://quipumemory.com first.
const HOST = "quipumemory.com";

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.protocol === "http:" || url.hostname === `www.${HOST}`) {
      url.protocol = "https:";
      url.hostname = HOST;
      return Response.redirect(url.toString(), 301);
    }
    return env.ASSETS.fetch(request);
  },
};
