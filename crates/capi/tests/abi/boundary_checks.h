#ifndef RX_ABI_BOUNDARY_CHECKS_H
#define RX_ABI_BOUNDARY_CHECKS_H

#include "rustymetal.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define COUNT(array) (sizeof(array) / sizeof((array)[0]))

static const uint32_t prompt[] = {1, 4, 7};

static void expect(rx_status_t actual, rx_status_t want, const char *call, const char *message) {
    if (actual == want && (message == NULL || strstr(rx_last_error(), message))) return;
    fprintf(stderr, "%s returned %d, expected %d (%s); last error: %s\n",
            call, (int)actual, (int)want, message ? message : "", rx_last_error());
    exit(EXIT_FAILURE);
}

#define OK(call) expect((call), RX_OK, #call, NULL)
#define REFUSE(call, code, message) expect((call), (code), #call, (message))
#define INVALID(call, message) REFUSE((call), RX_ERR_INVALID_ARGUMENT, (message))

#endif
