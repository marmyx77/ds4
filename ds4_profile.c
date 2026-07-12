#include "ds4.h"

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

static bool word_is(const char *value, const char *word) {
    return value && word && strcasecmp(value, word) == 0;
}

bool ds4_toggle_parse(const char *value, ds4_toggle *out) {
    if (!value || !out) return false;
    if (!value[0] || word_is(value, "1") || word_is(value, "true") ||
        word_is(value, "on") || word_is(value, "yes")) {
        *out = DS4_TOGGLE_ON;
        return true;
    }
    if (word_is(value, "0") || word_is(value, "false") ||
        word_is(value, "off") || word_is(value, "no")) {
        *out = DS4_TOGGLE_OFF;
        return true;
    }
    if (word_is(value, "auto")) {
        *out = DS4_TOGGLE_AUTO;
        return true;
    }
    return false;
}

bool ds4_glm_router_ahead_parse(
        const char *value,
        ds4_glm_router_ahead_mode *out) {
    if (!value || !out) return false;
    if (word_is(value, "auto")) {
        *out = DS4_GLM_ROUTER_AHEAD_AUTO;
        return true;
    }
    if (word_is(value, "0") || word_is(value, "false") ||
        word_is(value, "off") || word_is(value, "no")) {
        *out = DS4_GLM_ROUTER_AHEAD_OFF;
        return true;
    }
    if (!value[0] || word_is(value, "1") || word_is(value, "true") ||
        word_is(value, "on") || word_is(value, "yes") ||
        word_is(value, "advisory")) {
        *out = DS4_GLM_ROUTER_AHEAD_ADVISORY;
        return true;
    }
    if (word_is(value, "2") || word_is(value, "install")) {
        *out = DS4_GLM_ROUTER_AHEAD_INSTALL;
        return true;
    }
    return false;
}

static bool env_toggle(const char *name, ds4_toggle *out) {
    const char *value = getenv(name);
    if (!value) return false;
    if (ds4_toggle_parse(value, out)) return true;
    fprintf(stderr,
            "ds4: ignoring invalid %s=%s (expected auto/on/off or 1/0)\n",
            name,
            value);
    return false;
}

static bool env_router_mode(
        const char *name,
        ds4_glm_router_ahead_mode *out) {
    const char *value = getenv(name);
    if (!value) return false;
    if (ds4_glm_router_ahead_parse(value, out)) return true;
    fprintf(stderr,
            "ds4: ignoring invalid %s=%s (expected off/advisory/install)\n",
            name,
            value);
    return false;
}

static uint32_t env_lookahead(const char *name, uint32_t fallback) {
    const char *value = getenv(name);
    if (!value || !value[0]) return fallback;
    char *end = NULL;
    errno = 0;
    const long parsed = strtol(value, &end, 10);
    if (errno != 0 || end == value || *end != '\0' || parsed < 1 || parsed > 4) {
        fprintf(stderr,
                "ds4: ignoring invalid %s=%s (expected 1..4)\n",
                name,
                value);
        return fallback;
    }
    return (uint32_t)parsed;
}

static bool toggle_value(ds4_toggle value, bool fallback) {
    if (value == DS4_TOGGLE_ON) return true;
    if (value == DS4_TOGGLE_OFF) return false;
    return fallback;
}

void ds4_metal_ssd_profile_resolve(
        const ds4_engine_options *options,
        bool is_glm,
        bool ssd_streaming,
        ds4_metal_ssd_profile *out) {
    if (!options || !out) return;

    const bool glm_gold = is_glm &&
                          options->backend == DS4_BACKEND_METAL &&
                          ssd_streaming;
    out->name = glm_gold ? "glm52-metal-ssd-gold-v1" : "default";
    out->glm_indexed_prefill_prepare = glm_gold;
    out->glm_router_ahead = glm_gold ?
        DS4_GLM_ROUTER_AHEAD_ADVISORY : DS4_GLM_ROUTER_AHEAD_OFF;
    out->glm_router_ahead_lookahead = 1;
    out->streaming_expert_readahead = !glm_gold;

    /* Legacy environment overrides are read once here.  ENABLE variables
     * accept explicit false values; DISABLE=0 means "do not disable" and
     * therefore leaves the profile default intact. */
    ds4_toggle env_value = DS4_TOGGLE_AUTO;
    if (env_toggle("DS4_METAL_ENABLE_GLM_INDEXED_PREFILL_PREPARE", &env_value) &&
        env_value != DS4_TOGGLE_AUTO) {
        out->glm_indexed_prefill_prepare = env_value == DS4_TOGGLE_ON;
    }
    if (env_toggle("DS4_METAL_DISABLE_GLM_INDEXED_PREFILL_PREPARE", &env_value) &&
        env_value == DS4_TOGGLE_ON) {
        out->glm_indexed_prefill_prepare = false;
    }

    ds4_glm_router_ahead_mode env_router = DS4_GLM_ROUTER_AHEAD_AUTO;
    if (env_router_mode("DS4_GLM_ROUTER_AHEAD_PREFETCH", &env_router) &&
        env_router != DS4_GLM_ROUTER_AHEAD_AUTO) {
        out->glm_router_ahead = env_router;
    }
    out->glm_router_ahead_lookahead = env_lookahead(
            "DS4_GLM_ROUTER_AHEAD_LOOKAHEAD",
            out->glm_router_ahead_lookahead);

    if (env_toggle("DS4_METAL_ENABLE_STREAMING_EXPERT_READAHEAD", &env_value) &&
        env_value != DS4_TOGGLE_AUTO) {
        out->streaming_expert_readahead = env_value == DS4_TOGGLE_ON;
    }
    if (env_toggle("DS4_METAL_DISABLE_STREAMING_EXPERT_READAHEAD", &env_value) &&
        env_value == DS4_TOGGLE_ON) {
        out->streaming_expert_readahead = false;
    }

    /* Typed API/CLI values have final precedence. */
    out->glm_indexed_prefill_prepare = toggle_value(
            options->glm_indexed_prefill_prepare,
            out->glm_indexed_prefill_prepare);
    if (options->glm_router_ahead >= DS4_GLM_ROUTER_AHEAD_OFF &&
        options->glm_router_ahead <= DS4_GLM_ROUTER_AHEAD_INSTALL) {
        out->glm_router_ahead = options->glm_router_ahead;
    }
    if (options->glm_router_ahead_lookahead >= 1 &&
        options->glm_router_ahead_lookahead <= 4) {
        out->glm_router_ahead_lookahead = options->glm_router_ahead_lookahead;
    }
    out->streaming_expert_readahead = toggle_value(
            options->streaming_expert_readahead,
            out->streaming_expert_readahead);
}
