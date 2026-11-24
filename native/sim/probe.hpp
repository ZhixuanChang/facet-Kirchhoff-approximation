#pragma once
#include <string>

namespace muss {
struct ProbeInfo {
    std::string device_name;
    int major, minor, runtime_version;
    bool kernel_verified;
};
ProbeInfo probe_device();
}
