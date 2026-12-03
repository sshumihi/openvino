// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "compiled_model.hpp"
#include "llm_test_helpers.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "unit_test_utils/mocks/openvino/runtime/mock_icore.hpp"

namespace {

class FakeCompiledModel final : public ov::ICompiledModel {
public:
    FakeCompiledModel(const std::shared_ptr<ov::Model>& model,
                      const std::shared_ptr<const ov::IPlugin>& plugin,
                      const std::string& device)
        : ov::ICompiledModel(model, plugin, nullptr, nullptr),
          m_model(model),
          m_device(device) {}

    void export_model(std::ostream&) const override {}
    std::shared_ptr<const ov::Model> get_runtime_model() const override {
        return m_model;
    }
    void set_property(const ov::AnyMap&) override {}
    ov::Any get_property(const std::string& name) const override {
        if (name == ov::execution_devices.name()) {
            return std::vector<std::string>{m_device};
        }
        OPENVINO_THROW("Unsupported property: ", name);
    }
    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override {
        OPENVINO_THROW("Not used in this test");
    }

private:
    std::shared_ptr<ov::Model> m_model;
    std::string m_device;
};

std::shared_ptr<ov::Model> make_relu_model() {
    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 16});
    param->output(0).get_tensor().set_names({"input"});
    auto relu = std::make_shared<ov::op::v0::Relu>(param);
    auto result = std::make_shared<ov::op::v0::Result>(relu);
    result->output(0).get_tensor().set_names({"output"});
    return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{param}, "relu_model");
}

// Records the device and the properties of every subgraph compile that NPUW sends to a device.
struct CompileLog {
    std::mutex mutex;
    std::vector<std::pair<std::string, ov::AnyMap>> compiles;
};

std::shared_ptr<testing::NiceMock<ov::MockICore>> make_core(const std::shared_ptr<const ov::IPlugin>& plugin,
                                                            const std::shared_ptr<CompileLog>& log) {
    auto core = std::make_shared<testing::NiceMock<ov::MockICore>>();

    // Like the real core, keep only the properties the device plugin lists as supported.
    // The custom-kernel keys are private NPU compiler options, so no plugin lists them.
    ON_CALL(*core, get_supported_property(testing::_, testing::_, testing::_))
        .WillByDefault([](const std::string&, const ov::AnyMap& properties, const bool) {
            const std::set<std::string> supported = {ov::hint::performance_mode.name()};
            ov::AnyMap filtered;
            for (const auto& [key, value] : properties) {
                if (supported.count(key)) {
                    filtered.emplace(key, value);
                }
            }
            return filtered;
        });
    ON_CALL(*core, get_property(testing::_, testing::_, testing::_))
        .WillByDefault([](const std::string&, const std::string& name, const ov::AnyMap&) -> ov::Any {
            if (name == ov::available_devices.name()) {
                return std::vector<std::string>{};
            }
            if (name == ov::intel_npu::compiler_version.name()) {
                return int64_t{0};
            }
            if (name == ov::device::architecture.name()) {
                return std::string{};
            }
            if (name == ov::supported_properties.name() || name == ov::internal::supported_properties.name()) {
                return std::vector<ov::PropertyName>{};
            }
            return {};
        });
    ON_CALL(*core, get_property(testing::_, testing::_))
        .WillByDefault([](const std::string&, const std::string& name) -> ov::Any {
            if (name == ov::available_devices.name()) {
                return std::vector<std::string>{};
            }
            if (name == ov::supported_properties.name()) {
                return std::vector<ov::PropertyName>{};
            }
            if (name == ov::intel_npu::compiler_version.name()) {
                return static_cast<int64_t>(0);
            }
            if (name == ov::device::architecture.name()) {
                return std::string{};
            }
            return {};
        });
    ON_CALL(*core,
            compile_model(testing::Matcher<const std::shared_ptr<const ov::Model>&>(testing::_),
                          testing::Matcher<const std::string&>(testing::_),
                          testing::Matcher<const ov::AnyMap&>(testing::_)))
        .WillByDefault([plugin, log](const std::shared_ptr<const ov::Model>& submodel,
                                     const std::string& device,
                                     const ov::AnyMap& props) {
            {
                std::lock_guard<std::mutex> lock(log->mutex);
                log->compiles.emplace_back(device, props);
            }
            return ov::SoPtr<ov::ICompiledModel>{
                std::make_shared<FakeCompiledModel>(std::const_pointer_cast<ov::Model>(submodel), plugin, device)};
        });
    return core;
}

TEST(NPUWDeviceProperties, SubgraphCompilesKeepCustomKernelKeys) {
    auto plugin = std::make_shared<ov::test::npuw::NullPlugin>();
    auto log = std::make_shared<CompileLog>();
    auto core = make_core(plugin, log);  // the plugin holds the core by a weak pointer
    plugin->set_core(core);

    const ov::AnyMap props = {{"NPU_USE_NPUW", "YES"},
                              {"NPUW_DEVICES", "NPU"},
                              {"OV_EXTENSION_LIB_PATH", "/opt/kernels/libcustom_op.so"},
                              {"OV_CUSTOM_KERNEL_CONFIG_PATH", "/opt/kernels/custom_config.xml"},
                              {"OV_UNLISTED_OPTION", "dropped"}};
    auto compiled = std::make_shared<ov::npuw::CompiledModel>(make_relu_model(), plugin, props);

    ASSERT_FALSE(log->compiles.empty()) << "NPUW compiled no subgraph";
    for (const auto& [device, sub_props] : log->compiles) {
        ASSERT_EQ(device, "NPU");
        ASSERT_EQ(sub_props.count("OV_EXTENSION_LIB_PATH"), 1u);
        EXPECT_EQ(sub_props.at("OV_EXTENSION_LIB_PATH").as<std::string>(), "/opt/kernels/libcustom_op.so");
        ASSERT_EQ(sub_props.count("OV_CUSTOM_KERNEL_CONFIG_PATH"), 1u);
        EXPECT_EQ(sub_props.at("OV_CUSTOM_KERNEL_CONFIG_PATH").as<std::string>(), "/opt/kernels/custom_config.xml");
        // Only the two custom-kernel keys pass the filter; other keys the plugin doesn't list stay dropped.
        EXPECT_EQ(sub_props.count("OV_UNLISTED_OPTION"), 0u);
    }
}

TEST(NPUWDeviceProperties, CpuSubgraphCompilesDropCustomKernelKeys) {
    auto plugin = std::make_shared<ov::test::npuw::NullPlugin>();
    auto log = std::make_shared<CompileLog>();
    auto core = make_core(plugin, log);  // the plugin holds the core by a weak pointer
    plugin->set_core(core);

    const ov::AnyMap props = {{"NPU_USE_NPUW", "YES"},
                              {"NPUW_DEVICES", "CPU"},
                              {"OV_EXTENSION_LIB_PATH", "/opt/kernels/libcustom_op.so"},
                              {"OV_CUSTOM_KERNEL_CONFIG_PATH", "/opt/kernels/custom_config.xml"}};
    auto compiled = std::make_shared<ov::npuw::CompiledModel>(make_relu_model(), plugin, props);

    ASSERT_FALSE(log->compiles.empty()) << "NPUW compiled no subgraph";
    for (const auto& [device, sub_props] : log->compiles) {
        ASSERT_EQ(device, "CPU");
        EXPECT_EQ(sub_props.count("OV_EXTENSION_LIB_PATH"), 0u);
        EXPECT_EQ(sub_props.count("OV_CUSTOM_KERNEL_CONFIG_PATH"), 0u);
    }
}

}  // namespace
